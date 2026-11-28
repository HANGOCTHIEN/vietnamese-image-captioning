"""Inference adapters for the existing KTVIC source; no retraining."""
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
MODELS = {
    'lstm': ('CNN + LSTM', 'checkpoints/lstm/best.pt'),
    'attention_lstm': ('CNN + LSTM + Attention', 'checkpoints/attention_lstm/best.pt'),
    'transformer': ('CNN + Transformer Decoder', 'checkpoints/transformer/best.pt'),
    'clip_scst': ('CLIP ViT + BARTpho + SCST', 'checkpoints/clip_bartpho/best_scst.pt'),
}


def resolve(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def vocab_path(saved, override=''):
    if override.strip():
        path = resolve(override.strip())
    elif saved and resolve(saved).is_file():
        path = resolve(saved)
    else:
        path = ROOT / 'data/processed/vocab.json'
    if not path.is_file():
        raise FileNotFoundError(f'Không tìm thấy vocab: {path}. Hãy nhập đúng đường dẫn.')
    return path


@dataclass
class Runner:
    kind: str
    model: object
    tokenizer: object
    device: object
    transform: object
    encoder: object = None
    default_length: int = 40
    max_length: int = 128
    note: str = ''

    def caption(self, image, beams=4):
        import torch
        from image_captioning.engine.generate import generate_batch
        with torch.inference_mode():
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            start = perf_counter()
            image = image.convert('RGB')
            length = min(self.default_length, self.max_length)
            if self.kind == 'clip_scst':
                pixels = self.transform(images=image, return_tensors='pt')['pixel_values'].to(self.device)
                if self.device.type == 'cuda':
                    pixels = pixels.half()
                features = self.encoder(pixel_values=pixels, output_hidden_states=True).hidden_states[-2]
                text = self.model.generate(features, self.tokenizer, num_beams=beams, max_length=length)[0]
            elif self.kind == 'legacy_transformer':
                x = self.transform(image).unsqueeze(0).to(self.device)
                _, spatial = self.encoder(x)
                if beams > 1:
                    ids = self.model.beam_search(spatial, self.tokenizer.bos_id, self.tokenizer.eos_id, beam_size=beams, max_len=length)
                else:
                    ids = self.model.greedy_generate(spatial, self.tokenizer.bos_id, self.tokenizer.eos_id, max_len=length)[0]
                text = self.tokenizer.decode(ids)
            else:
                x = self.transform(image).unsqueeze(0).to(self.device)
                text = generate_batch(self.model, x, self.tokenizer, length)[0]['caption']
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            return text.strip(), (perf_counter()-start)*1000


def load_runner(kind, checkpoint, device_name='auto', vocab_override='', clip_name='openai/clip-vit-base-patch16'):
    import torch
    from image_captioning.engine.factory import select_device, build_model, sha256_file
    from image_captioning.engine.vocab import load_vocab
    from image_captioning.models.cnn_encoder import CNNEncoder
    from torchvision.models import ResNet50_Weights
    path = resolve(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'Không tìm thấy checkpoint: {path}')
    device = select_device(device_name)
    # Only trusted local weights; never fall back to unsafe pickle loading.
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError('Checkpoint không phải dictionary.')
    if kind == 'clip_scst':
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel
        from image_captioning.models.clip_bartpho import ClipBartpho
        if 'model' not in ckpt or 'bart_name' not in ckpt.get('args', {}):
            raise ValueError('Checkpoint CLIP cần model và args.bart_name theo train_clip_bartpho.py.')
        bart_name = ckpt['args']['bart_name']
        dim = ckpt['model']['ln.weight'].numel()
        tok = AutoTokenizer.from_pretrained(bart_name)
        model = ClipBartpho(bart_name, clip_dim=dim)
        model.load_state_dict(ckpt['model'], strict=True)
        processor = CLIPImageProcessor.from_pretrained(clip_name)
        vision = CLIPVisionModel.from_pretrained(clip_name)
        if vision.config.hidden_size != dim:
            raise ValueError(f'CLIP hidden_size={vision.config.hidden_size} không khớp checkpoint ({dim}).')
        if device.type == 'cuda':
            vision = vision.half()
        return Runner(kind, model.to(device).eval(), tok, device, processor, vision.to(device).eval(), note='CLIP lớp áp chót; beam search. Xác nhận đúng checkpoint SCST và CLIP ID.')
    transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
    if 'model_state_dict' in ckpt:
        config = ckpt.get('model_config')
        if not isinstance(config, dict) or config.get('model', {}).get('name') != kind or ckpt.get('model_name', kind) != kind:
            raise ValueError(f'Checkpoint không khớp mô hình {kind} hoặc thiếu model_config.')
        vp = vocab_path(config.get('data', {}).get('vocab'), vocab_override)
        vocab = load_vocab(vp)
        if not ckpt.get('vocab_sha256') or sha256_file(vp) != ckpt['vocab_sha256']:
            raise ValueError('Vocab SHA256 không khớp checkpoint; cần vocab gốc lúc train.')
        model = build_model(config, vocab, random_encoder=True)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        precomputed = bool(config.get('data', {}).get('feature_dir'))
        if precomputed:
            # factory intentionally creates a random CNN when training from cached features.
            # The cache extractor uses pretrained IMAGENET1K_V2; restore that exact CNN.
            model.encoder = CNNEncoder(pretrained=True, freeze_backbone=True)
        max_len = 128
        if kind == 'transformer' and hasattr(model.decoder, 'pos_enc'):
            max_len = model.decoder.pos_enc.pe.size(1)-1
        return Runner(kind, model.to(device).eval(), vocab, device, transform,
                      default_length=int(config.get('generation', {}).get('max_new_tokens', 40)), max_length=max_len,
                      note='Greedy prefix. ' + ('Khôi phục ResNet50 ImageNet V2 do train từ cached features.' if precomputed else 'Dùng encoder từ checkpoint.'))
    if kind == 'transformer' and 'decoder' in ckpt and 'config' in ckpt:
        from image_captioning.data.tokenizer_vi import VietnameseTokenizer
        from image_captioning.models.transformer_decoder import TransformerCaptionDecoder
        vp = vocab_path(ckpt.get('vocab_path'), vocab_override)
        tok = VietnameseTokenizer.load_vocab(vp)
        cfg = ckpt['config']
        if len(tok.token_to_id) != cfg['vocab_size']:
            raise ValueError('Kích thước vocab không khớp Transformer checkpoint.')
        decoder = TransformerCaptionDecoder(**cfg)
        decoder.load_state_dict(ckpt['decoder'], strict=True)
        encoder = CNNEncoder(pretrained=True, freeze_backbone=True).to(device).eval()
        return Runner('legacy_transformer', decoder.to(device).eval(), tok, device, transform, encoder,
                      default_length=30, max_length=decoder.pos_enc.pe.size(1)-1,
                      note='Transformer checkpoint decoder-only; không có hash vocab, cần dùng đúng vocab gốc.')
    raise ValueError(f'Không nhận dạng được schema checkpoint cho {kind}.')
