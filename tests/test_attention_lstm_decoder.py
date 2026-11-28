import json
from pathlib import Path

from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from image_captioning.data.dataset import KTVICDataset, create_dataloader
from image_captioning.data.tokenizer_vi import VietnameseTokenizer
from image_captioning.models.attention_lstm_decoder import (
    AttentionLSTMDecoder,
    BahdanauAttention,
    SpecialTokens,
)
from image_captioning.models.caption_model import CaptionModel
from image_captioning.models.cnn_encoder import CNNEncoder


# ==============================================================================
# 1. KIỂM THỬ ĐỒNG BỘ TOKEN ĐẶC BIỆT & BAHADANAU ATTENTION
# ==============================================================================


def test_special_tokens_synced_with_tokenizer():
    """Đảm bảo SpecialTokens khớp 100% với VietnameseTokenizer."""
    assert SpecialTokens.PAD_IDX == VietnameseTokenizer.pad_id == 0
    assert SpecialTokens.BOS_IDX == VietnameseTokenizer.bos_id == 1
    assert SpecialTokens.SOS_IDX == VietnameseTokenizer.bos_id == 1
    assert SpecialTokens.EOS_IDX == VietnameseTokenizer.eos_id == 2
    assert SpecialTokens.UNK_IDX == VietnameseTokenizer.unk_id == 3

    assert SpecialTokens.PAD_TOKEN == VietnameseTokenizer.special_tokens["pad"]
    assert SpecialTokens.BOS_TOKEN == VietnameseTokenizer.special_tokens["bos"]
    assert SpecialTokens.EOS_TOKEN == VietnameseTokenizer.special_tokens["eos"]
    assert SpecialTokens.UNK_TOKEN == VietnameseTokenizer.special_tokens["unk"]


def test_bahdanau_attention_shapes_distribution_and_grad():
    """Kiểm tra shape, tổng phân phối xác suất alpha = 1.0 và gradient của Attention."""
    batch_size, num_pixels, encoder_dim, decoder_dim = 4, 49, 2048, 512
    attn = BahdanauAttention(
        encoder_dim=encoder_dim,
        decoder_dim=decoder_dim,
        attention_dim=256,
    )

    spatial_features = torch.randn(
        batch_size, num_pixels, encoder_dim, requires_grad=True
    )
    decoder_hidden = torch.randn(batch_size, decoder_dim, requires_grad=True)

    context, alpha = attn(spatial_features, decoder_hidden)

    assert context.shape == (batch_size, encoder_dim)
    assert alpha.shape == (batch_size, num_pixels)
    assert (alpha >= 0.0).all()
    assert torch.allclose(alpha.sum(dim=1), torch.ones(batch_size), atol=1e-5)

    loss = context.sum()
    loss.backward()
    assert spatial_features.grad is not None
    assert decoder_hidden.grad is not None


# ==============================================================================
# 2. KIỂM THỬ KIẾN TRÚC DECODER & CÁC CẤU HÌNH ABLATION
# ==============================================================================


@pytest.mark.parametrize(
    "use_attention,use_deep_output",
    [
        (False, False),  # Baseline CNN + LSTM (không Attention)
        (True, False),   # CNN + Bahdanau Attention LSTM
        (True, True),    # CNN + Attention LSTM + Deep Output
        (False, True),   # CNN + LSTM + Deep Output
    ],
)
def test_decoder_ablation_configs_forward_and_backward(
    use_attention: bool,
    use_deep_output: bool,
):
    """Kiểm tra forward/backward qua toàn bộ tổ hợp Ablation với chuẩn input_ids [B, T]."""
    batch_size, max_len, vocab_size = 3, 9, 40
    decoder = AttentionLSTMDecoder(
        vocab_size=vocab_size,
        embed_dim=64,
        decoder_dim=128,
        attention_dim=64,
        encoder_dim=2048,
        use_attention=use_attention,
        use_deep_output=use_deep_output,
    )

    spatial_features = torch.randn(batch_size, 49, 2048)

    captions = torch.randint(4, vocab_size, (batch_size, max_len))
    captions[:, 0] = SpecialTokens.BOS_IDX
    captions[0, 5] = SpecialTokens.EOS_IDX
    captions[0, 6:] = SpecialTokens.PAD_IDX
    captions[1:, -1] = SpecialTokens.EOS_IDX

    input_ids = captions[:, :-1]
    target_ids = captions[:, 1:]

    logits = decoder(spatial_features, input_ids)

    assert logits.shape == (batch_size, max_len - 1, vocab_size)
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        target_ids.reshape(-1),
        ignore_index=SpecialTokens.PAD_IDX,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert decoder.fc.weight.grad is not None
    assert torch.isfinite(decoder.fc.weight.grad).all()


def test_decoder_yaml_alias_kwargs():
    """Đảm bảo __init__ nhận đúng alias embedding_dim, hidden_dim và bỏ qua kwargs dư từ YAML."""
    decoder = AttentionLSTMDecoder(
        vocab_size=50,
        embedding_dim=128,
        hidden_dim=256,
        attention_dim=64,
        unused_yaml_param=True,
    )
    assert decoder.embed_dim == 128
    assert decoder.decoder_dim == 256


# ==============================================================================
# 3. KIỂM THỬ GREEDY SEARCH, BEAM SEARCH & TRẠNG THÁI SUBMODULE
# ==============================================================================


def test_generate_greedy_disables_dropout_and_preserves_submodule_states():
    """
    Đảm bảo generate_greedy():
    1. Tắt Dropout trong lúc sinh câu (deterministic dù decoder đang ở train()).
    2. Khôi phục chính xác trạng thái train của decoder sau khi chạy xong.
    """
    decoder = AttentionLSTMDecoder(
        vocab_size=50,
        encoder_dim=2048,
        dropout=0.5,
    )
    decoder.train()
    assert decoder.training is True
    assert decoder.dropout.training is True

    spatial_features = torch.randn(2, 49, 2048)
    ids_run1, alphas_run1 = decoder.generate_greedy(spatial_features, max_len=10)
    ids_run2, alphas_run2 = decoder.generate_greedy(spatial_features, max_len=10)

    assert torch.equal(ids_run1, ids_run2)
    assert torch.allclose(alphas_run1, alphas_run2)

    assert decoder.training is True
    assert decoder.dropout.training is True
    assert ids_run1.shape[0] == 2
    assert 1 <= ids_run1.shape[1] <= 10
    assert alphas_run1.shape == (2, ids_run1.shape[1], 49)


def test_beam_search_output_and_edge_cases():
    """Kiểm tra Beam Search trên spatial_features."""
    decoder = AttentionLSTMDecoder(vocab_size=50, encoder_dim=2048)
    decoder.train()

    spatial_single = torch.randn(1, 49, 2048)

    seq, alphas = decoder.generate_beam_search(spatial_single, beam_size=3, max_len=8)
    assert isinstance(seq, list)
    assert all(isinstance(tok, int) for tok in seq)
    assert SpecialTokens.BOS_IDX not in seq
    assert SpecialTokens.EOS_IDX not in seq
    assert len(seq) <= 8
    assert alphas.shape == (len(seq), 49)
    assert decoder.training is True

    # Trường hợp max_len = 1
    seq_short, alphas_short = decoder.generate_beam_search(
        spatial_single, beam_size=3, max_len=1
    )
    assert len(seq_short) <= 1
    assert alphas_short.shape == (len(seq_short), 49)

    # Kiểm tra lỗi batch_size != 1
    with pytest.raises(ValueError, match="batch_size=1"):
        decoder.generate_beam_search(torch.randn(2, 49, 2048), beam_size=3)


# ==============================================================================
# 4. KIỂM THỬ TÍCH HỢP VỚI KTVICDataset & CaptionModel
# ==============================================================================


@pytest.fixture
def ktvic_mock_workspace(tmp_path: Path):
    """Tạo bộ dữ liệu mẫu chuẩn schema JSONL của prepare_ktvic.py."""
    images_dir = tmp_path / "data" / "images" / "train"
    processed_dir = tmp_path / "data" / "processed"
    images_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    records = [
        {
            "image_id": 1,
            "image_filename": "ktvic_001.jpg",
            "image_path": "data/images/train/ktvic_001.jpg",
            "captions": [
                "Một người đàn ông đang đá bóng trên sân cỏ.",
                "Cầu thủ mặc áo đỏ sút quả bóng.",
            ],
            "annotation_ids": [101, 102],
            "original_split": "train",
        },
        {
            "image_id": 2,
            "image_filename": "ktvic_002.jpg",
            "image_path": "data/images/train/ktvic_002.jpg",
            "captions": [
                "Hai đứa trẻ đang chơi đùa trong công viên.",
                "Các em nhỏ chạy nhảy trên bãi cỏ xanh.",
            ],
            "annotation_ids": [201, 202],
            "original_split": "train",
        },
    ]

    for row in records:
        img = Image.new("RGB", (256, 256), color=(100, 150, 200))
        img.save(tmp_path / row["image_path"])

    train_jsonl = processed_dir / "train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    vocab = VietnameseTokenizer(min_freq=1).build_vocab(
        cap for row in records for cap in row["captions"]
    )
    vocab_path = processed_dir / "vocab.json"
    vocab.save_vocab(vocab_path)

    return tmp_path, train_jsonl, vocab_path


def test_full_ktvic_pipeline_integration(ktvic_mock_workspace):
    """Kiểm thử luồng chạy thật: KTVICDataset -> CaptionModel (CNNEncoder + AttentionLSTMDecoder)."""
    project_root, train_jsonl, vocab_path = ktvic_mock_workspace
    vocab = VietnameseTokenizer.load_vocab(vocab_path)

    caption_dataset = KTVICDataset(
        jsonl_path=train_jsonl,
        vocab=vocab,
        mode="caption",
        project_root=project_root,
    )
    train_loader = create_dataloader(caption_dataset, batch_size=2, shuffle=False)
    batch = next(iter(train_loader))

    encoder = CNNEncoder(pretrained=False, freeze_backbone=True)
    decoder = AttentionLSTMDecoder(
        vocab_size=len(vocab),
        embed_dim=64,
        decoder_dim=128,
        attention_dim=64,
        encoder_dim=encoder.encoder_dim,
        use_attention=True,
        use_deep_output=True,
    )
    model = CaptionModel(encoder=encoder, decoder=decoder, feature_mode="spatial")
    model.train()

    input_ids = batch["caption_ids"][:, :-1]
    target_ids = batch["caption_ids"][:, 1:]

    logits = model(batch["images"], input_ids)
    assert logits.shape == (2, input_ids.size(1), len(vocab))

    loss = F.cross_entropy(
        logits.reshape(-1, len(vocab)),
        target_ids.reshape(-1),
        ignore_index=SpecialTokens.PAD_IDX,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert all(p.grad is None for p in encoder.backbone.parameters())
    assert decoder.fc.weight.grad is not None

    # Kiểm tra suy luận qua spatial features
    _, spatial_feats = encoder(batch["images"])
    sampled_ids, greedy_alphas = decoder.generate_greedy(spatial_feats, max_len=12)
    assert sampled_ids.shape[0] == 2
    assert greedy_alphas.shape == (2, sampled_ids.size(1), 49)