"""Local-only Social Caption Studio. Run: python src/image_captioning/demo/app_studio.py"""
from pathlib import Path
import gc
import io
import os
import sys
import threading
from typing import Literal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, SecretStr
from PIL import Image, ImageOps
from image_captioning.demo.social_inference import MODELS, resolve, load_runner
from image_captioning.demo.social_gpt import STYLES, rewrite

load_dotenv(ROOT / '.env', override=False)
WEB = Path(__file__).parent / 'web'
app = FastAPI(title='Social Caption Studio', docs_url=None, redoc_url=None, openapi_url=None)
app.mount('/assets', StaticFiles(directory=WEB), name='assets')
lock = threading.RLock()
runner = None
signature = None

class Settings(BaseModel):
    model: str = 'clip_scst'
    device: Literal['auto', 'cpu', 'cuda'] = 'auto'
    beams: int = Field(4, ge=1, le=6)
    paths: dict[str, str] = Field(default_factory=dict)
    vocab: str = ''
    clip_name: str = 'openai/clip-vit-base-patch16'

class RewriteRequest(BaseModel):
    caption: str = Field(min_length=1, max_length=5000)
    style: str = 'Tự nhiên'
    custom: str = Field('', max_length=300)
    count: int = Field(5, ge=1, le=10)
    tags_only: bool = False
    emoji: bool = True

@app.get('/')
def index():
    return FileResponse(WEB / 'index.html', headers={'Cache-Control': 'no-store'})

@app.get('/api/config')
def config():
    return {'models': [{'id': k, 'label': label, 'path': path, 'available': resolve(path).is_file()} for k,(label,path) in MODELS.items()], 'styles': STYLES, 'gemini_ready': bool(os.getenv('GEMINI_API_KEY','').strip()), 'gemini_model': os.getenv('GEMINI_MODEL','gemini-3.5-flash-lite')}

def release():
    global runner, signature
    runner = signature = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

class GeminiKeyRequest(BaseModel):
    api_key: SecretStr

@app.post('/api/gemini/key')
def set_gemini_key(body: GeminiKeyRequest):
    # Local single-user demo only. Never write the key to disk or return it.
    key = body.api_key.get_secret_value().strip()
    if not key or len(key) > 512 or any(c.isspace() for c in key):
        raise HTTPException(400, 'API key không hợp lệ. Hãy kiểm tra và nhập lại.')
    os.environ['GEMINI_API_KEY'] = key
    return {'gemini_ready': True}

@app.post('/api/cache/clear')
def clear():
    with lock:
        release()
    return {'ok': True}

def infer(kind, image, s):
    global runner, signature
    path = resolve(s.paths.get(kind, MODELS[kind][1]).strip())
    stat = path.stat()
    v = resolve(s.vocab.strip()) if s.vocab.strip() else ROOT / 'data/processed/vocab.json'
    vs = (v.stat().st_mtime_ns, v.stat().st_size) if v.is_file() else None
    sig = (kind, str(path), stat.st_mtime_ns, stat.st_size, s.device, s.vocab, vs, s.clip_name)
    if signature != sig:
        release()
        runner = load_runner(kind, str(path), s.device, s.vocab, s.clip_name)
        signature = sig
    caption, ms = runner.caption(image, s.beams)
    if not caption:
        raise ValueError('Mô hình trả caption rỗng.')
    return {'kind': kind, 'caption': caption, 'ms': ms, 'note': runner.note}

def decode_image(upload):
    raw = upload.file.read(20*1024*1024+1)
    if not raw or len(raw) > 20*1024*1024:
        raise HTTPException(400, 'Ảnh phải có dung lượng từ 1 byte đến 20 MB.')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in {'JPEG','PNG','WEBP'} or im.width*im.height > 25_000_000:
                raise ValueError('Chỉ hỗ trợ JPG, PNG, WEBP tối đa 25 megapixel.')
            return ImageOps.exif_transpose(im).convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, f'Không đọc được ảnh: {exc}') from exc

def parse_settings(settings):
    try:
        s = Settings.model_validate_json(settings)
        if s.model not in MODELS:
            raise ValueError('Mô hình không hợp lệ.')
        return s
    except ValueError as exc:
        raise HTTPException(400, 'Cấu hình mô hình không hợp lệ.') from exc

@app.post('/api/caption')
def caption(image: UploadFile = File(...), settings: str = Form(...)):
    s = parse_settings(settings)
    im = decode_image(image)
    with lock:
        try:
            return infer(s.model, im, s)
        except Exception as exc:
            raise HTTPException(400, f'{type(exc).__name__}: {exc}') from exc

@app.post('/api/compare')
def compare(image: UploadFile = File(...), settings: str = Form(...)):
    s = parse_settings(settings)
    im = decode_image(image)
    results = []
    with lock:
        for kind in MODELS:
            try:
                results.append(infer(kind, im, s))
            except Exception as exc:
                results.append({'kind':kind, 'error': f'{type(exc).__name__}: {exc}'})
    return {'results':results}

@app.post('/api/rewrite')
def rewrite_caption(body: RewriteRequest):
    try:
        caption, hashtags = rewrite(body.caption, body.style, body.custom, body.count, body.tags_only, body.emoji)
        return {'caption': caption, 'hashtags': hashtags}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f'Gemini thất bại ({type(exc).__name__}). Kiểm tra key, model ID, hạn mức và kết nối.') from exc

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8502)
