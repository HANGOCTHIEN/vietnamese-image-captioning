"""Training/validation dùng chung cho các CaptionModel trả raw logits [B,T,V]."""
from __future__ import annotations
import os
import random
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def token_loss(logits: torch.Tensor, targets: torch.Tensor, pad_token_id: int) -> tuple[torch.Tensor, int]:
    """Trả loss SUM và số target tokens không phải PAD, bao gồm EOS.

    Giữ nguyên hành vi cũ cho các nơi khác (smoke test...) đang gọi hàm này.
    Có sync GPU (.item()), vì vậy one_epoch dùng _token_loss_nosync bên dưới.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError(f"Shape mismatch: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}")
    valid = int((targets != pad_token_id).sum().item())
    if valid == 0:
        raise ValueError("Batch không có target token hợp lệ.")
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=pad_token_id, reduction="sum")
    return loss, valid


def _token_loss_nosync(logits: torch.Tensor, targets: torch.Tensor,
                       pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Như token_loss nhưng `valid` là tensor trên GPU, không gây sync CPU<->GPU."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError(f"Shape mismatch: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}")
    valid = (targets != pad_token_id).sum()
    # Tính loss ở float32 dù forward chạy bf16.
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=pad_token_id, reduction="sum")
    return loss, valid


def one_epoch(model: nn.Module, loader, pad_id: int, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None, grad_clip: float = 1.0,
              max_batches: int | None = None, *, use_amp: bool = False,
              forward_model: nn.Module | None = None) -> dict[str, float]:
    """Chạy 1 epoch.

    - model: model gốc (dùng để lấy params / train()/eval()).
    - forward_model: bản đã torch.compile (nếu có); chỉ dùng để forward.
    - Không có sync GPU trong vòng lặp: loss/token/cờ NaN-Inf được cộng dồn trên GPU
      và chỉ kiểm tra MỘT lần ở cuối epoch.
    """
    training = optimizer is not None
    model.train(training)
    fwd = forward_model if forward_model is not None else model
    non_blocking = device.type == "cuda"
    amp_enabled = bool(use_amp) and device.type == "cuda"
    trainable = [p for p in model.parameters() if p.requires_grad] if training and grad_clip > 0 else []

    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = torch.zeros((), dtype=torch.long, device=device)
    bad = torch.zeros((), dtype=torch.bool, device=device)  # True nếu có loss/grad NaN-Inf
    total_batches = 0

    for batch in loader:
        use_precomputed = "features" in batch
        if use_precomputed:
            visual_input = batch["features"].to(device, non_blocking=non_blocking)
        else:
            visual_input = batch["images"].to(device, non_blocking=non_blocking)

        inputs = batch["input_ids"].to(device, non_blocking=non_blocking)
        targets = batch["target_ids"].to(device, non_blocking=non_blocking)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                if use_precomputed:
                    # Bỏ qua CNNEncoder, chạy thẳng qua decoder
                    logits = model.forward_from_features(visual_input, inputs)
                else:
                    logits = fwd(visual_input, inputs)

            loss_sum, valid = _token_loss_nosync(logits, targets, pad_id)
            loss = loss_sum / valid.clamp(min=1)
            bad |= ~torch.isfinite(loss)
            if training:
                loss.backward()
                if grad_clip > 0:
                    norm = torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                    bad |= ~torch.isfinite(norm)
                optimizer.step()

        total_loss += loss_sum.detach().double()
        total_tokens += valid
        total_batches += 1
        if max_batches is not None and total_batches >= max_batches:
            break

    # Điểm sync duy nhất của epoch.
    if bool(bad.item()):
        raise FloatingPointError("Loss/Gradient NaN/Inf trong epoch — dừng thay vì lưu checkpoint sai.")
    tokens = int(total_tokens.item())
    if tokens == 0:
        raise RuntimeError("Không có batch hợp lệ.")
    return {"loss": float(total_loss.item()) / tokens, "tokens": float(tokens), "batches": float(total_batches)}


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomic save cùng thư mục, không để lại checkpoint ghi dở."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".{os.getpid()}.part")
    try:
        torch.save(payload, partial)
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()


def read_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Chỉ load checkpoint do chính nhóm tạo hoặc nguồn đáng tin cậy."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Checkpoint không đúng schema model_state_dict.")
    return payload


def train_full(model, train_loader, val_loader, config: dict[str, Any], vocab_sha256: str,
               data_sha256: str, output_dir: Path, pad_id: int, device: torch.device,
               *, resume: Path | None = None, overwrite: bool = False) -> list[dict[str, Any]]:
    """Chỉ chạy khi người dùng gọi CLI full-training; không gọi từ smoke test.

    Tuỳ chọn mới trong config["training"] (đều tuỳ chọn):
      - amp: bool, mặc định False -> bf16 autocast (chỉ có tác dụng trên CUDA).
        Tắt mặc định vì lstm_decoder yêu cầu feature float32.
      - torch_compile: bool, mặc định False -> torch.compile cho forward
        (cần Triton; trên Windows thường không có sẵn nên mặc định tắt)
    """
    cfg = config["training"]
    epochs = int(cfg["epochs"])
    patience = int(cfg["early_stopping_patience"])
    if epochs < 1 or patience < 1:
        raise ValueError("epochs và early_stopping_patience phải >=1")
    best_path, last_path = output_dir / "best.pt", output_dir / "last.pt"
    if resume is None and not overwrite and (best_path.exists() or last_path.exists()):
        raise FileExistsError("Checkpoint đã tồn tại. Hãy dùng --resume hoặc --overwrite-checkpoints có chủ đích.")

    is_cuda = device.type == "cuda"
    use_amp = bool(cfg.get("amp", False)) and is_cuda
    use_compile = bool(cfg.get("torch_compile", False)) and is_cuda

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]), weight_decay=float(cfg.get("weight_decay", 0)),
        fused=is_cuda,
    )
    start, best, stale = 0, float("inf"), 0
    if resume is not None:
        payload = read_checkpoint(resume, device)
        if payload.get("vocab_sha256") != vocab_sha256 or payload.get("data_sha256") != data_sha256:
            raise ValueError("Không resume: fingerprint vocab/data khác checkpoint.")
        if payload.get("model_name") != config["model"]["name"]:
            raise ValueError("Không resume: model name khác checkpoint.")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start = int(payload["epoch"]) + 1
        best = float(payload["best_val_loss"])
        stale = int(payload.get("stale_epochs", 0))

    # Compile SAU khi load state_dict. Chỉ dùng bản compiled để forward;
    # state_dict luôn lấy từ `model` gốc nên checkpoint không bị prefix "_orig_mod.".
    # dynamic=True vì độ dài caption (T) và batch cuối thay đổi, tránh recompile liên tục.
    fwd_model = torch.compile(model, dynamic=True) if use_compile else None

    history = []
    for epoch in range(start, epochs):
        train_stats = one_epoch(model, train_loader, pad_id, device, optimizer,
                                float(cfg.get("gradient_clip_norm", 1.0)),
                                use_amp=use_amp, forward_model=fwd_model)
        val_stats = one_epoch(model, val_loader, pad_id, device,
                              use_amp=use_amp, forward_model=fwd_model)
        improved = val_stats["loss"] < best - 1e-12
        if improved:
            best, stale = val_stats["loss"], 0
        else:
            stale += 1
        payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": best,
            "stale_epochs": stale,
            "model_name": config["model"]["name"],
            "feature_mode": config["model"]["feature_mode"],
            "model_config": config,
            "vocab_sha256": vocab_sha256,
            "data_sha256": data_sha256,
        }
        # Save best before last, otherwise pointers can refer to latest-only weights.
        if improved:
            save_checkpoint(best_path, payload)
        save_checkpoint(last_path, payload)
        entry = {"epoch": epoch + 1, "train_loss": train_stats["loss"],
                 "val_loss": val_stats["loss"], "best_val_loss": best}
        history.append(entry)
        print(f"epoch {epoch+1}/{epochs}: train={entry['train_loss']:.5f}, val={entry['val_loss']:.5f}")
        if stale >= patience:
            print(f"Early stopping: {stale} epochs không cải thiện validation loss")
            break
    return history