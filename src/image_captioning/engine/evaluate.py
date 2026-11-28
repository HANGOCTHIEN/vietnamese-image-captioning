"""Evaluation ở cấp ảnh với năm reference captions mỗi ảnh.

BLEU-1..4 và CIDEr dùng pycocoevalcap (không dùng PTBTokenizer tiếng Anh).
Input strings được tách token bằng cùng tokenizer tiếng Việt của dữ liệu KTVIC.
"""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import math
from .vocab import Vocab


def score_predictions(predictions: Mapping[str, str], references: Mapping[str, list[str]],
                      vocab: Vocab) -> dict[str, Any]:
    keys = set(predictions)
    if not keys or keys != set(references):
        raise ValueError("Prediction và reference phải có cùng tập image IDs không rỗng.")
    if any(not references[k] for k in keys):
        raise ValueError("Mỗi ảnh phải có ít nhất một reference caption.")
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise RuntimeError(
            "Để tính BLEU/CIDEr chuẩn cần cài pycocoevalcap: pip install pycocoevalcap. "
            "Không tạo metric giả hay thay thế bằng approximation."
        ) from exc
    # COCO metrics tokenize bằng khoảng trắng sau khi nhận câu. Tokenize tiếng Việt trước.
    ordered = sorted(keys)
    gts = {k: [" ".join(vocab.tokenize(t)) for t in references[k]] for k in ordered}
    res = {k: [" ".join(vocab.tokenize(predictions[k]))] for k in ordered}
    bleu_values, _ = Bleu(4).compute_score(gts, res)
    cider_value, _ = Cider().compute_score(gts, res)
    values = {f"BLEU-{n}": float(bleu_values[n-1]) for n in range(1, 5)}
    values["CIDEr"] = float(cider_value)
    if not all(math.isfinite(x) for x in values.values()):
        raise FloatingPointError("Metrics trả NaN/Inf.")
    return {
        "metrics": values,
        "images": len(keys),
        "metric_library": "pycocoevalcap",
        "tokenization": "image_captioning.data.tokenizer_vi / vocab.json strategy",
        "ptb_tokenizer_used": False,
        "cider_variant": "Cider (pycocoevalcap.cider.Cider)",
        "bleu_level": "corpus-level BLEU-1..4",
    }
