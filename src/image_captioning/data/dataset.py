"""PyTorch Dataset/DataLoader chung cho LSTM, Attention-LSTM và Transformer."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights

from .prepare_ktvic import DataValidationError, read_jsonl
from .tokenizer_vi import VietnameseTokenizer


class KTVICDataset(Dataset):
    def __init__(
        self, jsonl_path: str | Path, vocab: VietnameseTokenizer | str | Path | None = None,
        mode: str = "caption", transform: Callable | None = None,
        project_root: str | Path | None = None,
        feature_dir: str | Path | None = None,   # <--- THÊM THAM SỐ NÀY
        feature_mode: str = "global",            # <--- 'global' cho LSTM, 'spatial' cho Attention/Transformer
    ) -> None:
        if mode not in {"caption", "image"}:
            raise ValueError("mode phải là 'caption' hoặc 'image'.")
        if feature_mode not in {"global", "spatial"}:
            raise ValueError("feature_mode phải là 'global' hoặc 'spatial'.")
        self.project_root = (
            Path(project_root).resolve() if project_root is not None
            else Path(__file__).resolve().parents[3]
        )
        source = Path(jsonl_path)
        if not source.is_absolute():
            source = self.project_root / source
        self.records = read_jsonl(source)
        self.mode = mode
        self.feature_mode = feature_mode
        self.feature_dir = (self.project_root / feature_dir).resolve() if feature_dir else None

        self.vocab = VietnameseTokenizer.load_vocab(vocab) if isinstance(vocab, (str, Path)) else vocab
        if mode == "caption" and not isinstance(self.vocab, VietnameseTokenizer):
            raise TypeError("Caption mode cần vocabulary từ tokenizer_vi.VietnameseTokenizer.")
        self.transform = transform if transform is not None else ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.index = (
            [(image_index, caption_index)
             for image_index, row in enumerate(self.records)
             for caption_index in range(len(row["captions"]))]
            if mode == "caption" else [(image_index, None) for image_index in range(len(self.records))]
        )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict:
        image_index, caption_index = self.index[index]
        row = self.records[image_index]
        result = {"image_id": row["image_id"]}

        # NHÁNH 1: Đọc feature đã trích xuất sẵn (Cực nhanh)
        if self.feature_dir is not None:
            feat_path = self.feature_dir / f"{row['image_id']}.pt"
            if not feat_path.is_file():
                raise FileNotFoundError(f"Thiếu file feature: {feat_path}")
            data = torch.load(feat_path, map_location="cpu", weights_only=True)
            # Ép về float32 để tương thích với lstm_decoder
            result["features"] = data[self.feature_mode].float()
        # NHÁNH 2: Đọc ảnh gốc như cũ
        else:
            path = (self.project_root / row["image_path"]).resolve()
            if not path.is_relative_to(self.project_root):
                raise DataValidationError("image_path thoát khỏi project_root.")
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu ảnh image_id={row['image_id']}: {row['image_path']}")
            try:
                with Image.open(path) as image:
                    image.load()
                    rgb = image.convert("RGB")
                image_tensor = self.transform(rgb)
            except (OSError, ValueError, SyntaxError) as exc:
                raise DataValidationError(f"Không đọc/transform được ảnh image_id={row['image_id']}.") from exc
            result["image"] = image_tensor

        if self.mode == "image":
            result["references"] = list(row["captions"])
        else:
            caption = row["captions"][caption_index]
            result.update({
                "caption_ids": torch.tensor(self.vocab.encode(caption), dtype=torch.long),
                "caption": caption, "annotation_id": row["annotation_ids"][caption_index],
            })
        return result


def collate_fn(batch: list[dict]) -> dict:
    if not batch:
        raise ValueError("Không thể collate batch rỗng.")
    image_mode = "references" in batch[0]
    if any(("references" in sample) != image_mode for sample in batch):
        raise ValueError("Không trộn caption mode và image mode trong một batch.")

    result = {"image_ids": torch.tensor([sample["image_id"] for sample in batch], dtype=torch.long)}
    if "features" in batch[0]:
        result["features"] = torch.stack([sample["features"] for sample in batch])
    else:
        result["images"] = torch.stack([sample["image"] for sample in batch])

    if image_mode:
        result["references"] = [sample["references"] for sample in batch]
        return result

    sequences = [sample["caption_ids"] for sample in batch]
    pad = VietnameseTokenizer.pad_id
    result["caption_ids"] = pad_sequence(sequences, batch_first=True, padding_value=pad)
    result["input_ids"] = pad_sequence([sequence[:-1] for sequence in sequences], batch_first=True, padding_value=pad)
    result["target_ids"] = pad_sequence([sequence[1:] for sequence in sequences], batch_first=True, padding_value=pad)
    result["attention_mask"] = result["input_ids"].ne(pad)
    result["lengths"] = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    result["input_lengths"] = result["lengths"] - 1
    result["annotation_ids"] = torch.tensor([sample["annotation_id"] for sample in batch], dtype=torch.long)
    return result


def create_dataloader(
    dataset: KTVICDataset, batch_size: int = 32, shuffle: bool = False,
    num_workers: int = 4, seed: int = 42,   # <--- TĂNG MẶC ĐỊNH LÊN 4 WORKERS
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator,
        pin_memory=use_cuda,                          # <--- Đẩy RAM -> VRAM nhanh hơn
        persistent_workers=(num_workers > 0),         # <--- Giữ worker sống giữa các epoch
    )