"""Trích xuất trước global và spatial features từ CNNEncoder để tăng tốc training."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from image_captioning.data.dataset import KTVICDataset, collate_fn
from image_captioning.models.cnn_encoder import CNNEncoder


@torch.inference_mode()
def extract_split(jsonl_path: str, out_dir: Path, device: torch.device, batch_size: int = 64, num_workers: int = 4):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Dùng mode='image' để mỗi ảnh chỉ chạy qua ResNet đúng 1 lần duy nhất
    dataset = KTVICDataset(jsonl_path=jsonl_path, mode="image")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn, pin_memory=(device.type == "cuda")
    )

    encoder = CNNEncoder(pretrained=True, freeze_backbone=True).to(device).eval()

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        image_ids = batch["image_ids"].tolist()

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            global_feats, spatial_feats = encoder(images)

        # Lưu dưới dạng float16 để giảm 50% dung lượng ổ cứng và tăng tốc độ đọc I/O
        global_feats = global_feats.half().cpu()
        spatial_feats = spatial_feats.half().cpu()

        for i, img_id in enumerate(image_ids):
            torch.save(
                {"global": global_feats[i], "spatial": spatial_feats[i]},
                out_dir / f"{img_id}.pt"
            )
    print(f"Đã trích xuất xong {len(dataset)} ảnh vào {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True, help="Đường dẫn file train.jsonl hoặc val.jsonl")
    parser.add_argument("--out-dir", default="data/features", help="Thư mục lưu file .pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_split(args.jsonl, Path(args.out_dir), dev, args.batch_size, args.num_workers)