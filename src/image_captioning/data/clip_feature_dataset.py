import json

import torch
from torch.utils.data import Dataset


class ClipCaptionDataset(Dataset):
    """Mỗi mẫu = (đặc trưng CLIP đã cache, 1 caption).
    Mỗi ảnh có 5 caption nên được trải ra 5 mẫu."""

    def __init__(self, jsonl_path, feature_path):
        blob = torch.load(feature_path, map_location="cpu")
        self.features = blob["features"]  # [N, 197, 768], fp16
        id2idx = {img_id: k for k, img_id in enumerate(blob["image_ids"])}

        self.samples = []  # (chỉ số đặc trưng, caption)
        self.refs = {}     # chỉ số đặc trưng -> list caption tham chiếu
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                idx = id2idx[rec["image_id"]]
                self.refs.setdefault(idx, []).extend(rec["captions"])
                for cap in rec["captions"]:
                    self.samples.append((idx, cap))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        idx, cap = self.samples[i]
        return self.features[idx], cap


class CaptionCollator:
    """Gom batch: xếp chồng đặc trưng, token hóa caption bằng tokenizer BARTpho."""

    def __init__(self, tokenizer, max_len=48):
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, batch):
        feats = torch.stack([b[0] for b in batch])
        caps = [b[1] for b in batch]
        enc = self.tokenizer(
            caps,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100  # loss bỏ qua padding
        return {"feats": feats, "labels": labels}