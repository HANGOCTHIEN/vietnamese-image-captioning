"""Greedy autoregressive decoding, không cần caption tham chiếu."""
from __future__ import annotations
from typing import Any
import torch
from torch import Tensor
from .vocab import Vocab


@torch.inference_mode()
def generate_batch(model, images: Tensor, vocab: Vocab, max_new_tokens: int = 40) -> list[dict[str, Any]]:
    """Encoder chạy một lần; các decoder dùng chung giao diện forward prefix."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens phải >= 1")
    model.eval()
    features = model.encode_images(images)
    batch_size = images.shape[0]
    prefix = torch.full((batch_size, 1), vocab.bos_id, device=images.device, dtype=torch.long)
    ended = torch.zeros(batch_size, device=images.device, dtype=torch.bool)
    generated = [[] for _ in range(batch_size)]
    for _ in range(max_new_tokens):
        logits = model.forward_from_features(features, prefix)
        scores = logits[:, -1, :].clone()
        scores[:, vocab.bos_id] = -float("inf")
        scores[:, vocab.pad_id] = -float("inf")
        next_ids = scores.argmax(dim=-1)
        # Chỉ dùng EOS làm filler sau khi mẫu đã kết thúc.
        next_ids = torch.where(ended, torch.full_like(next_ids, vocab.eos_id), next_ids)
        for i, token in enumerate(next_ids.tolist()):
            if not bool(ended[i]):
                generated[i].append(int(token))
        ended |= next_ids == vocab.eos_id
        if bool(ended.all()):
            break
        prefix = torch.cat([prefix, next_ids.unsqueeze(1)], dim=1)
    return [{"caption": vocab.decode(ids), "token_ids": ids} for ids in generated]
