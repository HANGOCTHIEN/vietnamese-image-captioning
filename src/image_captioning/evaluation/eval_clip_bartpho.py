import argparse
import json
from pathlib import Path

import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from tqdm import tqdm
from transformers import AutoTokenizer

from image_captioning.data.clip_feature_dataset import ClipCaptionDataset
from image_captioning.models.clip_bartpho import ClipBartpho


def norm(s):
    return " ".join(s.lower().strip().split())  # chữ thường, bỏ khoảng trắng thừa


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--split", default="test")
    p.add_argument("--ckpt", default="checkpoints/clip_bartpho/best.pt")
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--tag", default="clip_bartpho")
    args = p.parse_args()

    root = Path(args.root)
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"

    ckpt = torch.load(root / args.ckpt, map_location="cpu")
    bart_name = ckpt["args"]["bart_name"]
    tokenizer = AutoTokenizer.from_pretrained(bart_name)

    model = ClipBartpho(bart_name)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = ClipCaptionDataset(
        root / "data/processed" / f"{args.split}.jsonl",
        root / "data/clip_features" / f"{args.split}.pt",
    )
    n = len(ds.features)

    preds = []
    for s in tqdm(range(0, n, args.batch_size), desc=f"sinh caption ({args.split})"):
        feats = ds.features[s : s + args.batch_size].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            preds.extend(model.generate(feats, tokenizer, num_beams=args.num_beams))

    res = {i: [norm(preds[i])] for i in range(n)}
    gts = {i: [norm(c) for c in ds.refs[i]] for i in range(n)}

    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)
    metrics = {
        "BLEU-1": bleu[0], "BLEU-2": bleu[1], "BLEU-3": bleu[2], "BLEU-4": bleu[3],
        "CIDEr": cider,
        "num_images": n, "num_beams": args.num_beams, "split": args.split,
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Lưu kết quả vào thư mục có sẵn của bạn
    pred_dir = root / "results/predictions"
    met_dir = root / "results/metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)
    with open(pred_dir / f"{args.tag}_{args.split}.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"idx": i, "pred": preds[i], "refs": ds.refs[i]},
                               ensure_ascii=False) + "\n")
    with open(met_dir / f"{args.tag}_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()