import json

import torch
from torch.utils.data import Dataset


class ClipCaptionDataset(Dataset):

    def __init__(self, jsonl_path, feature_path):
        blob = torch.load(feature_path, map_location="cpu")
        self.features = blob["features"]
        id2idx = {img_id: k for k, img_id in enumerate(blob["image_ids"])}

        self.samples = []
        self.refs = {}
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
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"feats": feats, "labels": labels}