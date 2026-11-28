from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from ..data.tokenizer_vi import VietnameseTokenizer
from .cnn_encoder import CNNEncoder


@dataclass(frozen=True)
class SpecialTokens:
    """
    Đồng bộ chỉ số token đặc biệt từ VietnameseTokenizer:
    pad=0 (<pad>), bos/sos=1 (<bos>), eos=2 (<eos>), unk=3 (<unk>).
    """

    PAD_TOKEN: str = VietnameseTokenizer.special_tokens["pad"]
    BOS_TOKEN: str = VietnameseTokenizer.special_tokens["bos"]
    EOS_TOKEN: str = VietnameseTokenizer.special_tokens["eos"]
    UNK_TOKEN: str = VietnameseTokenizer.special_tokens["unk"]

    PAD_IDX: int = VietnameseTokenizer.pad_id   # 0
    BOS_IDX: int = VietnameseTokenizer.bos_id   # 1
    SOS_IDX: int = VietnameseTokenizer.bos_id   # 1
    EOS_IDX: int = VietnameseTokenizer.eos_id   # 2
    UNK_IDX: int = VietnameseTokenizer.unk_id   # 3


@contextmanager
def _preserve_eval_mode(module: nn.Module):
    """Tạm thời chuyển sang eval() khi sinh caption rồi khôi phục trạng thái cũ."""
    states = {sub: sub.training for sub in module.modules()}
    try:
        module.eval()
        yield
    finally:
        for sub, was_training in states.items():
            sub.training = was_training


class BahdanauAttention(nn.Module):
    """Cơ chế Soft Attention (Xu et al., 2015 - Show, Attend and Tell)."""

    def __init__(
        self,
        encoder_dim: int = CNNEncoder.encoder_dim,
        decoder_dim: int = 512,
        attention_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self,
        spatial_features: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        att1 = self.encoder_att(spatial_features)                   # [B, num_pixels, attention_dim]
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)        # [B, 1, attention_dim]
        scores = self.full_att(self.tanh(att1 + att2)).squeeze(2)   # [B, num_pixels]

        alpha = self.softmax(scores)                                # [B, num_pixels]
        context = (spatial_features * alpha.unsqueeze(2)).sum(dim=1)  # [B, encoder_dim]
        return context, alpha


class AttentionLSTMDecoder(nn.Module):
    """
    Bộ giải mã LSTM tích hợp Bahdanau Attention, chuẩn hóa theo CaptionModel:
    - Nhận spatial_features [B, N, encoder_dim] và input_ids [B, T]
    - Trả về logits [B, T, vocab_size]
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        embedding_dim: int | None = None,  # Alias phòng trường hợp config YAML dùng tên embedding_dim
        decoder_dim: int = 512,
        hidden_dim: int | None = None,     # Alias phòng trường hợp config YAML dùng tên hidden_dim
        attention_dim: int = 256,
        encoder_dim: int = CNNEncoder.encoder_dim,
        pad_idx: int = SpecialTokens.PAD_IDX,
        sos_idx: int = SpecialTokens.BOS_IDX,
        eos_idx: int = SpecialTokens.EOS_IDX,
        dropout: float = 0.5,
        use_attention: bool = True,
        use_deep_output: bool = False,
        **kwargs,  # Hứng các tham số phụ từ config YAML (nếu có) để không báo lỗi TypeError
    ) -> None:
        super().__init__()
        effective_embed_dim = embedding_dim if embedding_dim is not None else embed_dim
        effective_decoder_dim = hidden_dim if hidden_dim is not None else decoder_dim

        self.vocab_size = vocab_size
        self.embed_dim = effective_embed_dim
        self.decoder_dim = effective_decoder_dim
        self.encoder_dim = encoder_dim
        self.pad_idx = pad_idx
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.use_attention = use_attention
        self.use_deep_output = use_deep_output

        self.attention = (
            BahdanauAttention(
                encoder_dim=encoder_dim,
                decoder_dim=effective_decoder_dim,
                attention_dim=attention_dim,
            )
            if use_attention
            else None
        )
        self.embedding = nn.Embedding(vocab_size, effective_embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(p=dropout)

        self.init_h = nn.Linear(encoder_dim, effective_decoder_dim)
        self.init_c = nn.Linear(encoder_dim, effective_decoder_dim)
        self.decode_step = nn.LSTMCell(effective_embed_dim + encoder_dim, effective_decoder_dim)

        if use_deep_output:
            self.deep_output = nn.Linear(
                effective_decoder_dim + encoder_dim + effective_embed_dim, effective_embed_dim
            )
            self.fc = nn.Linear(effective_embed_dim, vocab_size)
        else:
            self.fc = nn.Linear(effective_decoder_dim, vocab_size)

    def init_hidden_state(
        self, spatial_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Tính đặc trưng toàn cục trung bình từ spatial_features [B, N, D] -> [B, D]
        mean_spatial = spatial_features.mean(dim=1)
        h = torch.tanh(self.init_h(mean_spatial))
        c = torch.tanh(self.init_c(mean_spatial))
        return h, c

    def forward_step(
        self,
        prev_words: torch.Tensor,
        hidden_state: tuple[torch.Tensor, torch.Tensor],
        spatial_features: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        h, c = hidden_state
        embeddings = self.dropout(self.embedding(prev_words))

        if self.use_attention and self.attention is not None:
            context, alpha = self.attention(spatial_features, h)
        else:
            context = spatial_features.mean(dim=1)
            alpha = spatial_features.new_zeros(
                spatial_features.size(0), spatial_features.size(1)
            )

        lstm_input = torch.cat([embeddings, context], dim=1)
        h_next, c_next = self.decode_step(lstm_input, (h, c))

        if self.use_deep_output:
            combined = torch.cat([h_next, context, embeddings], dim=1)
            out_features = torch.tanh(self.deep_output(self.dropout(combined)))
            logits = self.fc(self.dropout(out_features))
        else:
            logits = self.fc(self.dropout(h_next))

        return logits, (h_next, c_next), alpha

    def forward(
        self,
        spatial_features: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Chuẩn hóa hoàn toàn với CaptionModel:
        Args:
            spatial_features: Tensor [B, num_pixels, encoder_dim]
            input_ids: Tensor [B, T] (đã cắt sẵn captions[:, :-1] từ engine/train.py)
        Returns:
            logits: Tensor [B, T, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        h, c = self.init_hidden_state(spatial_features)

        predictions = spatial_features.new_zeros(batch_size, seq_len, self.vocab_size)

        for t in range(seq_len):
            logits, (h, c), _ = self.forward_step(
                input_ids[:, t], (h, c), spatial_features
            )
            predictions[:, t, :] = logits

        return predictions

    @torch.inference_mode()
    def generate_greedy(
        self,
        spatial_features: torch.Tensor,
        max_len: int = 30,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _preserve_eval_mode(self):
            batch_size = spatial_features.size(0)
            device = spatial_features.device

            h, c = self.init_hidden_state(spatial_features)
            input_word = torch.full(
                (batch_size,), self.sos_idx, dtype=torch.long, device=device
            )

            sampled_ids = []
            alphas = []
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            for _ in range(max_len):
                logits, (h, c), alpha = self.forward_step(
                    input_word, (h, c), spatial_features
                )
                predicted = logits.argmax(dim=-1)
                predicted = torch.where(
                    finished,
                    torch.full_like(predicted, self.pad_idx),
                    predicted,
                )

                sampled_ids.append(predicted)
                alphas.append(alpha)

                finished |= predicted == self.eos_idx
                if finished.all():
                    break

                input_word = predicted

            return torch.stack(sampled_ids, dim=1), torch.stack(alphas, dim=1)

    @torch.inference_mode()
    def generate_beam_search(
        self,
        spatial_features: torch.Tensor,
        beam_size: int = 3,
        max_len: int = 30,
        length_penalty: float = 0.7,
    ) -> tuple[list[int], torch.Tensor]:
        if spatial_features.size(0) != 1:
            raise ValueError("generate_beam_search chỉ hỗ trợ batch_size=1.")

        with _preserve_eval_mode(self):
            k = beam_size
            num_pixels = spatial_features.size(1)
            device = spatial_features.device

            encoder_out = spatial_features.expand(k, num_pixels, self.encoder_dim)
            h, c = self.init_hidden_state(encoder_out)

            k_prev_words = torch.full(
                (k,), self.sos_idx, dtype=torch.long, device=device
            )
            seqs = k_prev_words.unsqueeze(1)
            seqs_alpha = spatial_features.new_zeros(k, 0, num_pixels)
            top_k_scores = spatial_features.new_zeros(k, 1)

            complete_seqs: list[list[int]] = []
            complete_seqs_alpha: list[torch.Tensor] = []
            complete_seqs_scores: list[float] = []

            for step in range(max_len):
                logits, (h, c), alpha = self.forward_step(
                    k_prev_words, (h, c), encoder_out
                )
                log_probs = F.log_softmax(logits, dim=-1)
                scores = top_k_scores.expand_as(log_probs) + log_probs

                if step == 0:
                    top_k_scores, top_k_words = scores[0].topk(k, dim=0)
                else:
                    top_k_scores, top_k_words = scores.view(-1).topk(k, dim=0)

                prev_beam_inds = top_k_words // self.vocab_size
                next_word_inds = top_k_words % self.vocab_size

                seqs = torch.cat(
                    [seqs[prev_beam_inds], next_word_inds.unsqueeze(1)], dim=1
                )
                seqs_alpha = torch.cat(
                    [seqs_alpha[prev_beam_inds], alpha[prev_beam_inds].unsqueeze(1)],
                    dim=1,
                )

                incomplete_inds = [
                    ind
                    for ind, next_word in enumerate(next_word_inds)
                    if next_word.item() != self.eos_idx
                ]
                complete_inds = list(
                    set(range(len(next_word_inds))) - set(incomplete_inds)
                )

                if complete_inds:
                    for ind in complete_inds:
                        seq_list = seqs[ind].tolist()
                        norm_score = top_k_scores[ind].item() / (
                            max(1, len(seq_list) - 1) ** length_penalty
                        )
                        complete_seqs.append(seq_list)
                        complete_seqs_alpha.append(seqs_alpha[ind])
                        complete_seqs_scores.append(norm_score)

                k -= len(complete_inds)
                if k == 0:
                    break

                seqs = seqs[incomplete_inds]
                seqs_alpha = seqs_alpha[incomplete_inds]
                h = h[prev_beam_inds[incomplete_inds]]
                c = c[prev_beam_inds[incomplete_inds]]
                encoder_out = encoder_out[prev_beam_inds[incomplete_inds]]
                top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
                k_prev_words = next_word_inds[incomplete_inds]

            if k > 0:
                for ind in range(seqs.size(0)):
                    seq_list = seqs[ind].tolist()
                    norm_score = top_k_scores[ind].item() / (
                        max(1, len(seq_list) - 1) ** length_penalty
                    )
                    complete_seqs.append(seq_list)
                    complete_seqs_alpha.append(seqs_alpha[ind])
                    complete_seqs_scores.append(norm_score)

            best_idx = complete_seqs_scores.index(max(complete_seqs_scores))
            raw_best_seq = complete_seqs[best_idx]
            raw_best_alpha = complete_seqs_alpha[best_idx]

            clean_seq: list[int] = []
            valid_steps = 0
            for step_idx, tok in enumerate(raw_best_seq[1:]):
                if tok == self.eos_idx:
                    break
                clean_seq.append(int(tok))
                valid_steps = step_idx + 1

            return clean_seq, raw_best_alpha[:valid_steps]