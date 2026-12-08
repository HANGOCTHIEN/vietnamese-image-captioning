"""Đánh giá các checkpoint CNN captioning trên tập test KTVIC."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


MODELS = ("lstm", "attention_lstm", "transformer")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm BLEU-1..4 và CIDEr trên tập test KTVIC")
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--run-name", help="Hậu tố tên kết quả, ví dụ run2 khi chạy lại")
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size và --max-new-tokens phải lớn hơn 0")
    if args.run_name is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("--run-name chỉ nhận chữ cái ASCII, chữ số, dấu gạch ngang và gạch dưới")

    from evaluate_models import main as evaluate

    models = MODELS if args.model == "all" else (args.model,)
    suffix = f"_{args.run_name}" if args.run_name else ""
    for model in models:
        print(f"Đang đánh giá {model} trên tập test KTVIC...", flush=True)
        evaluate([
            "--model", model,
            "--split", "test",
            "--allow-test",
            "--checkpoint", str(args.checkpoint_root / model / "best.pt"),
            "--device", args.device,
            "--batch-size", str(args.batch_size),
            "--max-new-tokens", str(args.max_new_tokens),
            "--output-prefix", f"{model}_test{suffix}",
        ])


if __name__ == "__main__":
    main()
