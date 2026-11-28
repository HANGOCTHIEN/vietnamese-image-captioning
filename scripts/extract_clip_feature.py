"""Trích đặc trưng CLIP ViT (lớp áp chót) cho từng split và lưu cache."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel


class ImageOnlyDataset(Dataset):
    def __init__(self, records, root, processor):
        self.records = records
        self.root = Path(root)
        self.processor = processor

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        img = Image.open(self.root / rec["image_path"]).convert("RGB")
        pixel = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return pixel, rec["image_id"]


def load_unique_records(jsonl_path):
    seen, records = set(), []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["image_id"] not in seen:
                seen.add(rec["image_id"])
                records.append(rec)
    return records


@torch.no_grad()
def extract_split(split, args, model, processor, device, dtype):
    jsonl = Path(args.root) / args.processed_dir / f"{split}.jsonl"
    records = load_unique_records(jsonl)
    loader = DataLoader(
        ImageOnlyDataset(records, args.root, processor),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    all_ids, all_feats = [], []
    for pixels, ids in tqdm(loader, desc=split):
        out = model(pixel_values=pixels.to(device, dtype), output_hidden_states=True)
        feats = out.hidden_states[-2]  # lớp áp chót: [B, 197, 768] với ViT-B/16
        all_feats.append(feats.cpu().to(torch.float16))
        all_ids.extend(ids.tolist())

    out_dir = Path(args.root) / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "image_ids": all_ids,
            "features": torch.cat(all_feats),  # [N, 197, 768], fp16
            "clip_model": args.clip_model,
        },
        out_dir / f"{split}.pt",
    )
    print(f"{split}: {len(all_ids)} ảnh -> {out_dir / f'{split}.pt'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="Thư mục gốc dự án")
    p.add_argument("--processed_dir", default="data/processed")
    p.add_argument("--out_dir", default="data/clip_features")
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch16")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = CLIPImageProcessor.from_pretrained(args.clip_model)
    model = CLIPVisionModel.from_pretrained(args.clip_model, torch_dtype=dtype)
    model.to(device).eval()

    for split in args.splits:
        extract_split(split, args, model, processor, device, dtype)


if __name__ == "__main__":  # bắt buộc trên Windows khi num_workers > 0
    main()