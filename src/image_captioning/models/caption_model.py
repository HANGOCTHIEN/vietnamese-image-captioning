"""Bộ nối CNN Encoder và một decoder chú thích ảnh.

Không phụ thuộc vào kiến trúc cụ thể của decoder. Hợp đồng forward:
    encoder(images) -> (global_features, spatial_features)
    decoder(features, input_ids) -> logits [B, T, V]
"""
from __future__ import annotations

from torch import Tensor, nn


class CaptionModel(nn.Module):
    """Dùng global features cho LSTM, spatial features cho attention/Transformer."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, feature_mode: str) -> None:
        super().__init__()
        if feature_mode not in {"global", "spatial"}:
            raise ValueError("feature_mode phải là 'global' hoặc 'spatial'.")
        self.encoder = encoder
        self.decoder = decoder
        self.feature_mode = feature_mode

    def encode_images(self, images: Tensor) -> Tensor:
        """Chạy encoder đúng một lần và chọn đặc trưng mong muốn."""
        outputs = self.encoder(images)
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
            raise TypeError("CNN encoder phải trả (global_features, spatial_features).")
        global_features, spatial_features = outputs
        features = global_features if self.feature_mode == "global" else spatial_features
        expected_ndim = 2 if self.feature_mode == "global" else 3
        if not isinstance(features, Tensor) or features.ndim != expected_ndim:
            raise ValueError(f"Đặc trưng {self.feature_mode} phải có {expected_ndim} dimensions.")
        return features

    def forward_from_features(self, features: Tensor, input_ids: Tensor) -> Tensor:
        """Teacher-forcing forward trên visual features đã mã hóa."""
        logits = self.decoder(features, input_ids)
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise TypeError("Decoder phải trả raw logits Tensor [B, T, V].")
        if logits.shape[:2] != input_ids.shape:
            raise ValueError(
                f"Decoder trả shape {tuple(logits.shape)}, mong đợi batch/sequence {tuple(input_ids.shape)}."
            )
        return logits

    def forward(self, images: Tensor, input_ids: Tensor) -> Tensor:
        return self.forward_from_features(self.encode_images(images), input_ids)
