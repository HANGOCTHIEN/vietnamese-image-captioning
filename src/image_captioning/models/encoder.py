"""Alias tương thích tên encoder.py trong cấu trúc dự án cuối.

Source of truth vẫn là cnn_encoder.py. Không sao chép/ghi đè backbone.
"""
from .cnn_encoder import CNNEncoder

__all__ = ["CNNEncoder"]
