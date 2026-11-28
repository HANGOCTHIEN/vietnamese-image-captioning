"""Khởi tạo mô hình và DataLoader theo config; kiểm tra API decoder thực tế khi runtime.

Không sửa decoder từ đồng đội. Chỉ hỗ trợ source đã tồn tại.
"""
from __future__ import annotations
import importlib
import inspect
from pathlib import Path
import hashlib
import torch
from torch import nn
from .config import repo_path
from .vocab import Vocab
from image_captioning.models.caption_model import CaptionModel


class IntegrationError(RuntimeError):
    """Decoder đã có nhưng không tương thích với contract chung."""


_DECODERS = {
    "lstm": ("lstm_decoder", ("LSTMDecoder",)),
    "attention_lstm": ("attention_lstm_decoder", ("AttentionLSTMDecoder", "AttentionDecoder", "DecoderWithAttention")),
    "transformer": ("transformer_decoder", ("TransformerDecoder", "TranformerDecoder", "ImageCaptionTransformer", "TransformerCaptionDecoder")),
}
_ALIAS = {
    "embedding_dim": ("embed_dim", "embed_size", "embedding_size"),
    "hidden_dim": ("hidden_size", "decoder_dim", "lstm_hidden_size"),
    "pad_token_id": ("pad_idx", "padding_idx"),
    "encoder_dim": ("feature_dim", "visual_dim", "image_feature_dim", "image_dim"),
    "nhead": ("num_heads", "n_heads", "n_head"),
    "num_layers": ("n_layers", "decoder_layers", "n_layer"),
    "dim_feedforward": ("ffn_dim", "feedforward_dim", "d_ff"),
}


def _constructor_args(cls: type[nn.Module], values: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    target = {k: p for k, p in sig.parameters.items() if k != "self" and p.kind not in
              (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)}
    args = {}
    for key, value in values.items():
        if key in target:
            args[key] = value
        for alias in _ALIAS.get(key, ()):
            if alias in target and alias not in args:
                args[alias] = value
    missing = [key for key, p in target.items() if key not in args and p.default is inspect.Parameter.empty]
    if missing:
        raise IntegrationError(
            f"{cls.__module__}.{cls.__name__} yêu cầu constructor parameters {missing}; "
            "cần đối chiếu source decoder thực tế, không tự sửa file đồng đội."
        )
    return args


def build_model(config: dict, vocab: Vocab, *, random_encoder: bool = False) -> CaptionModel:
    from image_captioning.models.cnn_encoder import CNNEncoder
    model_cfg = config["model"]
    data_cfg = config.get("data", {})
    name = str(model_cfg["name"])
    if name not in _DECODERS:
        raise ValueError(f"Model {name!r} chưa được đăng ký.")

    e = config.get("encoder", {})
    if e.get("architecture", "resnet50") != "resnet50":
        raise ValueError("Overlay hiện hỗ trợ CNN Encoder ResNet50 hiện có.")

    # Nếu dùng feature_dir (đã trích xuất sẵn) thì không cần load weights ResNet50 lúc train
    # giúp tiết kiệm RAM và thời gian khởi tạo, vẫn giữ nguyên kiến trúc để load checkpoint sau này
    use_precomputed = bool(data_cfg.get("feature_dir"))
    load_pretrained = bool(e.get("pretrained", True)) and not random_encoder and not use_precomputed

    encoder = CNNEncoder(
        pretrained=load_pretrained,
        freeze_backbone=bool(e.get("freeze_backbone", True)),
    )

    module_name, names = _DECODERS[name]
    try:
        module = importlib.import_module(f"image_captioning.models.{module_name}")
    except (ImportError, ModuleNotFoundError) as exc:
        raise IntegrationError(f"Decoder {name} chưa import được: {exc}") from exc
    cls = next((getattr(module, n) for n in names if isinstance(getattr(module, n, None), type)), None)
    if cls is None:
        raise IntegrationError(f"Không tìm thấy class {names} trong module {module.__name__}.")

    values = {
        **config.get("decoder", {}),
        "vocab_size": vocab.size,
        "pad_token_id": vocab.pad_id,
        "encoder_dim": int(e.get("encoder_dim", getattr(encoder, "encoder_dim", 2048))),
    }
    args = _constructor_args(cls, values)
    try:
        decoder = cls(**args)
    except Exception as exc:
        raise IntegrationError(f"Khởi tạo {cls.__name__} thất bại với args={args}: {exc}") from exc

    mode = model_cfg.get("feature_mode", "global" if name == "lstm" else "spatial")
    return CaptionModel(encoder, decoder, mode)


def build_dataloaders(config: dict, vocab: Vocab):
    """Khởi tạo train_loader và val_loader tự động hỗ trợ precomputed features từ config."""
    from image_captioning.data.dataset import KTVICDataset, create_dataloader

    data_cfg = config["data"]
    train_cfg = config.get("training", {})
    model_cfg = config["model"]

    name = str(model_cfg["name"])
    feature_mode = model_cfg.get("feature_mode", "global" if name == "lstm" else "spatial")
    feature_dir = data_cfg.get("feature_dir")

    batch_size = int(train_cfg.get("batch_size", 32))
    # Đọc num_workers từ train_cfg (hoặc data_cfg nếu có) theo đúng cấu trúc base.yaml
    num_workers = int(train_cfg.get("num_workers", data_cfg.get("num_workers", 4)))
    seed = int(config.get("seed", train_cfg.get("seed", 42)))

    train_dataset = KTVICDataset(
        jsonl_path=repo_path(data_cfg["train"]),       # <--- Bọc thêm repo_path()
        vocab=repo_path(data_cfg["vocab"]),
        mode="caption",
        feature_dir=repo_path(feature_dir) if feature_dir else None,
        feature_mode=feature_mode,
    )
    val_dataset = KTVICDataset(
        jsonl_path=repo_path(data_cfg["val"]),         # <--- Bọc thêm repo_path()
        vocab=repo_path(data_cfg["vocab"]),
        mode="caption",
        feature_dir=repo_path(feature_dir) if feature_dir else None,
        feature_mode=feature_mode,
    )
    train_loader = create_dataloader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, seed=seed
    )

    val_loader = create_dataloader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed
    )
    return train_loader, val_loader


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with repo_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device phải là auto, cpu hoặc cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA đã được yêu cầu nhưng không khả dụng.")
    return torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")