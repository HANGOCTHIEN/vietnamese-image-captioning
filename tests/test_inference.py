"""Tests độc lập cho overlay; không đòi dữ liệu KTVIC hoặc download pretrained weights."""
from __future__ import annotations
import sys
from pathlib import Path
import json
import types
import torch
import pytest
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_captioning.models.caption_model import CaptionModel
from image_captioning.engine.config import deep_merge
from image_captioning.engine.vocab import Vocab, load_vocab
from image_captioning.engine.train import token_loss, one_epoch, save_checkpoint, read_checkpoint
from image_captioning.engine.generate import generate_batch


class DummyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        p = self.proj(x.mean(dim=(2, 3)))
        return p, p.unsqueeze(1).repeat(1, 2, 1)


class DummyDecoder(nn.Module):
    def __init__(self, size=8):
        super().__init__()
        self.emb = nn.Embedding(size, 4)
        self.linear = nn.Linear(4, size)

    def forward(self, feats, tokens):
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        return self.linear(self.emb(tokens) + feats.unsqueeze(1))


def fixture_vocab():
    return Vocab({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
                  "một": 4, "người": 5, "đang": 6, ".": 7},
                 {"tokenization": {"strategy": "syllable"}})


def test_caption_wrapper_forward_and_gradient():
    encoder = DummyEncoder()
    model = CaptionModel(encoder, DummyDecoder(), "global")
    x = torch.randn(2, 3, 4, 4)
    tok = torch.tensor([[1, 4, 5], [1, 5, 0]])
    logits = model(x, tok)
    assert logits.shape == (2, 3, 8)
    logits.sum().backward()
    assert encoder.proj.weight.grad is not None
    assert model.decoder.linear.weight.grad is not None
    assert encoder.calls == 1


def test_spatial_forward():
    model = CaptionModel(DummyEncoder(), DummyDecoder(), "spatial")
    assert model(torch.randn(1, 3, 4, 4), torch.ones(1, 2, dtype=torch.long)).shape == (1, 2, 8)


def test_invalid_feature_mode():
    with pytest.raises(ValueError):
        CaptionModel(DummyEncoder(), DummyDecoder(), "unknown")


def test_token_loss_padding_and_eos():
    targets = torch.tensor([[4, 2, 0]])
    logits = torch.zeros(1, 3, 8, requires_grad=True)
    loss, count = token_loss(logits, targets, pad_token_id=0)
    assert count == 2
    assert loss.item() == pytest.approx(2 * torch.log(torch.tensor(8.)).item())
    loss.backward()
    assert torch.allclose(logits.grad[0, 2], torch.zeros(8))
    assert not torch.allclose(logits.grad[0, 1], torch.zeros(8))  # EOS included


def test_bad_token_loss_shape():
    with pytest.raises(ValueError):
        token_loss(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.long), 0)


def test_one_epoch_train_val_and_batch_size_one():
    model = CaptionModel(DummyEncoder(), DummyDecoder(), "global")
    batch = {"images": torch.randn(1, 3, 4, 4),
             "input_ids": torch.tensor([[1, 4, 5]]),
             "target_ids": torch.tensor([[4, 5, 2]])}
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    trained = one_epoch(model, [batch], 0, torch.device("cpu"), opt)
    assert trained["loss"] > 0
    before = [p.detach().clone() for p in model.parameters()]
    valid = one_epoch(model, [batch], 0, torch.device("cpu"))
    assert valid["loss"] > 0
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), before))


class FakeGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode_calls = 0

    def encode_images(self, images):
        self.encode_calls += 1
        return images[:, 0, 0, 0:1]

    def forward_from_features(self, features, prefix):
        b, t = prefix.shape
        logits = torch.full((b, t, 8), -1000.)
        # First image immediately emits EOS; second emits 'một' before EOS.
        for i in range(b):
            token = 2 if features[i, 0] < 0 or t > 1 else 4
            logits[i, -1, token] = 1000.
        return logits


def test_generation_eos_per_image_and_single_encoder_call():
    model = FakeGenerator()
    images = torch.zeros(2, 3, 4, 4)
    images[0, 0, 0, 0] = -1.
    images[1, 0, 0, 0] = 1.
    outputs = generate_batch(model, images, fixture_vocab(), max_new_tokens=8)
    assert outputs[0]["token_ids"] == [2]
    assert outputs[1]["token_ids"] == [4, 2]
    assert model.encode_calls == 1
    assert outputs[1]["caption"] == "một"


def test_generation_limit():
    class NoEOS(FakeGenerator):
        def forward_from_features(self, f, p):
            x = torch.zeros(len(f), len(p[0]), 8)
            x[:, -1, 4] = 100
            return x
    output = generate_batch(NoEOS(), torch.zeros(1, 3, 4, 4), fixture_vocab(), 3)
    assert output[0]["token_ids"] == [4, 4, 4]


def test_yaml_deep_merge():
    assert deep_merge({"model": {"a": 1, "b": 2}}, {"model": {"a": 3}}) == {"model": {"a": 3, "b": 2}}


def test_vocab_validation_and_decode(tmp_path):
    obj = {"token_to_id": fixture_vocab().token_to_id, "tokenization": {"strategy": "syllable"}}
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
    vocab = load_vocab(path)
    assert vocab.decode([1, 4, 5, 7, 2, 0]) == "một người."
    assert vocab.size == 8


def test_checkpoint_save_and_load(tmp_path):
    checkpoint = {"model_state_dict": {"w": torch.ones(2)}, "epoch": 0}
    path = tmp_path / "best.pt"
    save_checkpoint(path, checkpoint)
    restored = read_checkpoint(path, torch.device("cpu"))
    assert torch.equal(restored["model_state_dict"]["w"], torch.ones(2))
    assert not list(tmp_path.glob("*.part"))


def test_optional_cider_explicit_dependency(monkeypatch):
    from image_captioning.engine.evaluate import score_predictions
    # pycocoevalcap chỉ có thể tính sau khi cài; không giả metric nếu thiếu.
    if __import__("importlib").util.find_spec("pycocoevalcap") is None:
        with pytest.raises(RuntimeError, match="pycocoevalcap"):
            score_predictions({"1": "một người"}, {"1": ["một người"]}, fixture_vocab())
    else:
        pytest.skip("Dùng bộ dữ liệu thật để nghiệm thu metric COCO đã cài.")
