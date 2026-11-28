"""Adapter tùy chọn cho một checkpoint image-captioning tiếng Việt đã kiểm chứng.

Không có default checkpoint vì không được tự giả định một model sinh tiếng Việt phù hợp.
Chỉ sử dụng khi người dùng truyền explicit Hugging Face model ID/path có cấu hình
VisionEncoderDecoderModel + image processor + tokenizer tương thích.
"""
from __future__ import annotations
from PIL import Image


class PretrainedVietnameseCaptioner:
    def __init__(self, model_name_or_path: str, *, device: str = "cpu", local_files_only: bool = False):
        if not model_name_or_path or not model_name_or_path.strip():
            raise ValueError("Phải truyền checkpoint tiếng Việt thực, không có default giả.")
        try:
            import torch
            from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
        except ImportError as exc:
            raise RuntimeError("Cài transformers trước khi sử dụng pretrained_vi.py") from exc
        self.torch = torch
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_name_or_path, local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_files_only)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name_or_path,
                    local_files_only=local_files_only).to(self.device).eval()

    def caption(self, image: Image.Image, *, max_new_tokens: int = 40) -> str:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.device)
        with self.torch.inference_mode():
            token_ids = self.model.generate(pixel_values=pixels, max_new_tokens=max_new_tokens)
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)[0].strip()
