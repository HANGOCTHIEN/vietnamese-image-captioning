"""Gradio demo cho checkpoint LSTM/Attention/Transformer có thật."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torchvision.models import ResNet50_Weights
from PIL import Image
from image_captioning.engine.config import repo_path
from image_captioning.engine.factory import build_model, select_device, sha256_file
from image_captioning.engine.train import read_checkpoint
from image_captioning.engine.generate import generate_batch
from image_captioning.engine.vocab import load_vocab


def create_app(checkpoint_path: str | Path, device_name: str = "auto"):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Cài gradio để chạy demo: pip install gradio") from exc
    path = repo_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Demo yêu cầu checkpoint đã train: {path}")
    device = select_device(device_name)
    state = read_checkpoint(path, device)
    config = state.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint không chứa model_config")
    vocab = load_vocab(repo_path(config["data"]["vocab"]))
    if sha256_file(config["data"]["vocab"]) != state.get("vocab_sha256"):
        raise ValueError("Vocab không khớp checkpoint")
    model = build_model(config, vocab, random_encoder=True).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    transform = ResNet50_Weights.IMAGENET1K_V2.transforms()

    def predict(image: Image.Image):
        if image is None:
            raise gr.Error("Vui lòng tải ảnh lên")
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        result = generate_batch(model, tensor, vocab, int(config.get("generation", {}).get("max_new_tokens", 40)))[0]
        return result["caption"]

    return gr.Interface(fn=predict, inputs=gr.Image(type="pil"), outputs=gr.Textbox(label="Chú thích tiếng Việt"),
                        title="KTVIC Image Captioning", description="Sử dụng checkpoint thật; không sinh câu từ mô hình ngẫu nhiên.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()
    create_app(args.checkpoint, args.device).launch()


if __name__ == "__main__":
    main()
