"""Evaluate checkpoint đã huấn luyện; test chỉ khi được chỉ định rõ."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_captioning.engine.config import repo_path
from image_captioning.engine.factory import build_model, select_device, sha256_file
from image_captioning.engine.generate import generate_batch
from image_captioning.engine.evaluate import score_predictions
from image_captioning.engine.io import make_loader
from image_captioning.engine.train import read_checkpoint
from image_captioning.engine.vocab import load_vocab
from image_captioning.models.cnn_encoder import CNNEncoder


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Đánh giá KTVIC multi-reference với checkpoint")
    p.add_argument("--model", choices=["lstm", "attention_lstm", "transformer"], default="lstm")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true", help="Bắt buộc nếu chấm test cuối cùng")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--output-prefix", default=None, help="Prefix mới cho một evaluation run")
    args = p.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        p.error("--split test cần --allow-test rõ ràng; không dùng test trong development")
    output_prefix = args.output_prefix or f"{args.model}_{args.split}"
    if any(c in output_prefix for c in ("/", "\\", "..")):
        raise ValueError("--output-prefix không được chứa đường dẫn")
    pred_path = repo_path(Path("results/predictions") / f"{output_prefix}.jsonl")
    score_path = repo_path(Path("results/metrics") / f"{output_prefix}.json")
    if pred_path.exists() or score_path.exists():
        raise FileExistsError("Output của run đã tồn tại; dùng --output-prefix mới để tránh ghi đè")
    device = select_device(args.device)
    checkpoint_path = repo_path(args.checkpoint)
    checkpoint = read_checkpoint(checkpoint_path, device)
    if checkpoint.get("model_name") != args.model:
        raise ValueError(f"Checkpoint model={checkpoint.get('model_name')!r} khác --model {args.model!r}")
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint thiếu model_config; không được đoán hyperparameters")
    data_config = config["data"]
    vocab = load_vocab(repo_path(data_config["vocab"]))
    if sha256_file(data_config["vocab"]) != checkpoint.get("vocab_sha256"):
        raise ValueError("Vocabulary hash mismatch — không đánh giá với mapping khác")
    if sha256_file("data/processed/data_report.json") != checkpoint.get("data_sha256"):
        raise ValueError("Data report fingerprint mismatch")
    # Không download ImageNet weights: state_dict của checkpoint cung cấp toàn bộ parameters.
    model = build_model(
        config,
        vocab,
        random_encoder=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    use_precomputed = bool(data_config.get("feature_dir"))

    if use_precomputed:
        print("[INFO] Detected precomputed features")

        model.encoder = CNNEncoder(
            pretrained=True,
            freeze_backbone=True
        )

        print("[INFO] Restored ResNet50 ImageNet V2")

    model = model.to(device)
    model.eval()
    loader = make_loader(data_config[args.split], vocab, mode="image", batch_size=args.batch_size)
    preds, refs, lines = {}, {}, []
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            start = time.perf_counter()
            generated = generate_batch(model, images, vocab, max_new_tokens=args.max_new_tokens)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            for ident, group, result in zip(batch["image_ids"], batch["references"], generated):
                key = str(ident)
                if key in preds:
                    raise ValueError(f"Dự đoán trùng image_id={key}")
                preds[key] = result["caption"]
                refs[key] = list(group)
                lines.append({"image_id": ident, "model": args.model, "caption": result["caption"],
                              "token_ids": result["token_ids"], "inference_time_ms_batch_per_image": elapsed_ms / len(generated)})
    scores = score_predictions(preds, refs, vocab)
    if pred_path.exists() or score_path.exists():
        raise FileExistsError("Output của run đã tồn tại; dùng --output-prefix mới để tránh ghi đè")
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in lines), encoding="utf-8")
    payload = {
        **scores, "model": args.model, "split": args.split,
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
        "vocab_sha256": checkpoint["vocab_sha256"], "data_sha256": checkpoint["data_sha256"],
        "generation": {"method": "greedy-prefix", "max_new_tokens": args.max_new_tokens},
        "references_per_image": sorted(set(len(x) for x in refs.values())),
    }
    score_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"predictions": str(pred_path), "metrics": str(score_path), **scores}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
