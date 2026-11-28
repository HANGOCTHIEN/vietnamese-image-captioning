"""Bộ đọc vocab.json KTVIC, không tái huấn luyện hay thay đổi từ vựng."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re
from typing import Any


@dataclass(frozen=True)
class Vocab:
    token_to_id: dict[str, int]
    metadata: dict[str, Any]

    @property
    def size(self) -> int:
        return max(self.token_to_id.values()) + 1

    @property
    def id_to_token(self) -> dict[int, str]:
        return {v: k for k, v in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def tokenize(self, text: str) -> list[str]:
        """Gọi tokenizer trong source hiện có; báo lỗi nếu không xác định được."""
        from importlib import import_module
        mod = import_module("image_captioning.data.tokenizer_vi")
        tokenizers = [getattr(mod, name, None) for name in ("tokenize", "tokenize_vi", "syllable_tokenize")]
        for cls_name in ("VietnameseTokenizer", "KTVICTokenizer", "TokenizerVI"):
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                try:
                    instance = cls()
                except TypeError:
                    continue
                tokenizers.extend(getattr(instance, n, None) for n in ("tokenize", "tokenize_text"))
        for method in tokenizers:
            if callable(method):
                try:
                    result = method(text)
                except TypeError:
                    continue
                if isinstance(result, (list, tuple)) and all(isinstance(x, str) for x in result):
                    return list(result)
        # Only a documented syllable-level fallback, not a guess for word/BPE vocab.
        strategy = str(self.metadata.get("tokenization", {}).get("strategy", "")).lower()
        if strategy in {"syllable", "syllable-level", "syllable_level"}:
            return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        raise RuntimeError(
            "Không xác định được tokenizer chính xác từ tokenizer_vi.py / vocab.json; "
            "không tự thay đổi tokenization của dữ liệu."
        )

    def encode(self, text: str) -> list[int]:
        return [self.bos_id] + [self.token_to_id.get(token, self.unk_id) for token in self.tokenize(text)] + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id}
        inverse = self.id_to_token
        tokens: list[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in specials:
                continue
            tokens.append(inverse.get(int(idx), "<unk>"))
        text = " ".join(tokens)
        text = re.sub(r"\s+([,.!?;:%\]\)\}])", r"\1", text)
        text = re.sub(r"([\[\(\{])\s+", r"\1", text)
        return text.strip()


def load_vocab(path: str | Path) -> Vocab:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("vocab.json phải là JSON object.")
    tokens = obj.get("token_to_id", obj.get("stoi"))
    if not isinstance(tokens, dict) or not tokens:
        raise ValueError("Không thấy token_to_id hoặc stoi trong vocab.json.")
    tok = {str(k): int(v) for k, v in tokens.items()}
    if len(set(tok.values())) != len(tok):
        raise ValueError("Vocabulary có token IDs trùng nhau.")
    for name, idx in (("<pad>", 0), ("<bos>", 1), ("<eos>", 2), ("<unk>", 3)):
        if tok.get(name) != idx:
            raise ValueError(f"Special token {name} phải có ID {idx}, thực tế {tok.get(name)}.")
    if set(tok.values()) != set(range(max(tok.values()) + 1)):
        raise ValueError("Vocabulary IDs phải liên tục từ 0; cần kiểm tra raw vocab.")
    return Vocab(tok, obj)
