"""CLI huấn luyện E0/E1/E2 (chỉ khi decoder thực tế tương thích)."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_captioning.engine.config import load_config, repo_path
from image_captioning.engine.factory import build_dataloaders, build_model, select_device, sha256_file
from image_captioning.engine.train import one_epoch, set_seed, train_full
from image_captioning.engine.vocab import load_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện KTVIC image captioning, không dùng test split")
    parser.add_argument("--model", choices=["lstm", "attention_lstm", "transformer"], default="lstm")
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default='cuda')
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="1 train batch + 1 val batch; không lưu checkpoint")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--overwrite-checkpoints", action="store_true")
    args = parser.parse_args()
    config = load_config(args.model, args.config)
    t = config["training"]
    for arg, key in ((args.batch_size, "batch_size"), (args.epochs, "epochs"), (args.device, "device")):
        if arg is not None:
            t[key] = arg
    if args.seed is not None:
        config["seed"] = args.seed
    set_seed(int(config["seed"]))
    device = select_device(t.get("device", "auto"))
    vocab = load_vocab(repo_path(config["data"]["vocab"]))

    # Cập nhật batch_size và num_workers vào config trước khi gọi build_dataloaders
    if args.smoke_test:
        t["batch_size"] = 2
        t["num_workers"] = 0

    train_loader, val_loader = build_dataloaders(config, vocab)
    model = build_model(config, vocab, random_encoder=args.smoke_test).to(device)

    if args.smoke_test:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optim = __import__("torch").optim.AdamW(trainable, lr=float(t["learning_rate"]))
        train_stats = one_epoch(model, train_loader, vocab.pad_id, device, optim, max_batches=1)
        val_stats = one_epoch(model, val_loader, vocab.pad_id, device, max_batches=1)
        print(json.dumps({"mode": "SMOKE_ONLY_NO_CHECKPOINT", "train": train_stats,
                          "validation": val_stats, "device": str(device)}, ensure_ascii=False, indent=2))
        return

    vocab_sha = sha256_file(config["data"]["vocab"])
    data_sha = sha256_file("data/processed/data_report.json")
    output_dir = repo_path(Path(t.get("checkpoint_root", "checkpoints")) / args.model)
    results_path = repo_path(Path("results/training_curves") / f"{args.model}_history.json")
    if results_path.exists() and not (args.overwrite_checkpoints or args.resume):
        raise FileExistsError(f"Không ghi đè history có sẵn: {results_path}")
    history = train_full(model, train_loader, val_loader, config, vocab_sha, data_sha,
                         output_dir, vocab.pad_id, device, resume=args.resume,
                         overwrite=args.overwrite_checkpoints)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Hoàn thành training. Checkpoint: {output_dir}; history: {results_path}")


if __name__ == "__main__":
    main()