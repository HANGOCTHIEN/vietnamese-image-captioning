import torch
import torch.nn as nn
from transformers import MBartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


class ClipBartpho(nn.Module):
    def __init__(self, bart_name="vinai/bartpho-syllable-base", clip_dim=768):
        super().__init__()
        self.bart = MBartForConditionalGeneration.from_pretrained(bart_name)
        d_model = self.bart.config.d_model
        self.ln = nn.LayerNorm(clip_dim)          # đặc trưng lớp áp chót chưa qua LayerNorm
        self.proj = nn.Linear(clip_dim, d_model)

    def encode_image(self, feats):
        return self.proj(self.ln(feats.float()))  # [B, 197, d_model]

    def forward(self, feats, labels=None):
        vis = self.encode_image(feats)
        # Bỏ qua encoder của BART: decoder cross-attend thẳng vào token ảnh
        return self.bart(
            encoder_outputs=BaseModelOutput(last_hidden_state=vis),
            labels=labels,
        )

    def set_stage(self, stage):
        """warmup: chỉ lớp chiếu + cross-attention của decoder. full: cả decoder."""
        for p in self.bart.parameters():
            p.requires_grad = False
        for p in list(self.ln.parameters()) + list(self.proj.parameters()):
            p.requires_grad = True

        dec = self.bart.model.decoder
        if stage == "warmup":
            for layer in dec.layers:
                for p in layer.encoder_attn.parameters():
                    p.requires_grad = True
                for p in layer.encoder_attn_layer_norm.parameters():
                    p.requires_grad = True
        else:
            for p in dec.parameters():  # gồm cả embedding dùng chung với lm_head
                p.requires_grad = True

    @torch.no_grad()
    def generate(self, feats, tokenizer, num_beams=4, max_length=40):
        vis = self.encode_image(feats)
        ids = self.bart.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=vis),
            decoder_start_token_id=tokenizer.eos_token_id,
            num_beams=num_beams,
            max_length=max_length,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        return tokenizer.batch_decode(ids, skip_special_tokens=True)