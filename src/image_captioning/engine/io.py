"""Adapter read-only từ processed KTVIC JSONL sang PyTorch DataLoader.

Adapter độc lập giúp chạy smoke test dù API Dataset của repo thực tế chưa được cung cấp.
Không sửa split, không huấn luyện lại vocab hoặc tokenizer.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision.models import ResNet50_Weights
from .config import repo_path
from .vocab import Vocab


def load_records(path: str | Path) -> list[dict[str, Any]]:
    output = []
    seen = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not all(k in item for k in ("image_id", "image_path", "captions")):
            raise ValueError(f"JSONL thiếu trường bắt buộc tại dòng {lineno}")
        ident = str(item["image_id"])
        if ident in seen:
            raise ValueError(f"Trùng image_id {ident} trong {path}")
        seen.add(ident)
        if not isinstance(item["captions"], list) or not item["captions"]:
            raise ValueError(f"Ảnh {ident} không có caption")
        output.append(item)
    if not output:
        raise ValueError(f"Không có records trong {path}")
    return output


class KTVICReadOnlyDataset(Dataset):
    """mode='caption': một mẫu mỗi caption; mode='image': một mẫu mỗi ảnh."""

    def __init__(self, jsonl: str | Path, vocab: Vocab, mode: str = "caption", transform=None) -> None:
        if mode not in ("caption", "image"):
            raise ValueError("mode phải là 'caption' hoặc 'image'")
        self.records = load_records(jsonl)
        self.vocab = vocab
        self.mode = mode
        self.transform = transform or ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.index: list[tuple[int, int]] = []
        if mode == "caption":
            self.index = [(i, j) for i, item in enumerate(self.records) for j in range(len(item["captions"]))]

    def __len__(self) -> int:
        return len(self.index) if self.mode == "caption" else len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.mode == "caption":
            img_ix, caption_ix = self.index[index]
        else:
            img_ix, caption_ix = index, None
        entry = self.records[img_ix]
        image_path = repo_path(entry["image_path"])
        with Image.open(image_path) as img:
            image = self.transform(img.convert("RGB"))
        result: dict[str, Any] = {"images": image, "image_ids": entry["image_id"]}
        if caption_ix is None:
            result["references"] = list(entry["captions"])
        else:
            ids = self.vocab.encode(entry["captions"][caption_ix])
            result["input_ids"] = torch.tensor(ids[:-1], dtype=torch.long)
            result["target_ids"] = torch.tensor(ids[1:], dtype=torch.long)
        return result


def _collate_caption(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    b = len(batch)
    t = max(len(item["input_ids"]) for item in batch)
    inputs = torch.full((b, t), pad_id, dtype=torch.long)
    targets = torch.full((b, t), pad_id, dtype=torch.long)
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        inputs[i, :n] = item["input_ids"]
        targets[i, :n] = item["target_ids"]
    return {
        "images": torch.stack([item["images"] for item in batch]),
        "input_ids": inputs,
        "target_ids": targets,
        "attention_mask": inputs != pad_id,
        "lengths": (inputs != pad_id).sum(dim=1),
        "image_ids": [item["image_ids"] for item in batch],
    }


def _collate_image(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([item["images"] for item in batch]),
        "image_ids": [item["image_ids"] for item in batch],
        "references": [item["references"] for item in batch],
    }


def make_loader(
    jsonl: str | Path, vocab: Vocab, *, mode: str, batch_size: int,
    shuffle: bool = False, num_workers: int = 0,
) -> DataLoader:
    """Đọc đúng JSONL hiện có; không sửa Dataset gốc trong src/data."""
    dataset = KTVICReadOnlyDataset(repo_path(jsonl), vocab, mode=mode)
    fn = (lambda batch: _collate_caption(batch, vocab.pad_id)) if mode == "caption" else _collate_image
    if batch_size < 1:
        raise ValueError("batch_size phải >= 1")
    # Windows multiprocessing: nested lambdas không pickle được, nên mặc định workers=0.
    if num_workers != 0:
        raise ValueError("Adapter read-only hiện chỉ hỗ trợ num_workers=0 trên Windows.")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, collate_fn=fn)
