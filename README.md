# Vietnamese Image Captioning

Dự án **Vietnamese Image Captioning** sinh mô tả tiếng Việt từ ảnh và cung cấp web demo `caption.studio` để so sánh nhiều kiến trúc Image Captioning, chỉnh sửa caption bằng Gemini và xem trước nội dung theo phong cách mạng xã hội.

Các kiến trúc chính trong project:

- **CNN + LSTM**
- **CNN + LSTM + Attention**
- **CNN + Transformer Decoder**
- **CLIP ViT + BARTpho + SCST** *(hỗ trợ inference trong app nếu đã có checkpoint; bộ script được cung cấp hiện chưa có script train model này)*

---

## 1. Cấu trúc project

Cấu trúc chính được sử dụng trong các lệnh của README:

```text
vietnamese-image-captioning/
├── checkpoints/
│   ├── lstm/
│   │   └── best.pt
│   ├── attention_lstm/
│   │   └── best.pt
│   ├── transformer/
│   │   └── best.pt
│   └── clip_bartpho/
│       └── best_scst.pt
│
├── configs/
│   ├── base.yaml
│   ├── lstm.yaml
│   ├── attention_lstm.yaml
│   └── transformer.yaml
│
├── data/
│   ├── raw/
│   ├── images/
│   ├── processed/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   ├── test.jsonl
│   │   ├── vocab.json
│   │   └── data_report.json
│   ├── features/
│   └── clip_features/
│
├── results/
│   ├── training_curves/
│   ├── predictions/
│   └── metrics/
│
├── scripts/
│   ├── prepare_data.py
│   ├── extract_features.py
│   ├── extract_clip_feature.py
│   ├── train_model.py
│   ├── evaluate_models.py
│   └── plot_loss.py
│
└── src/
    └── image_captioning/
        └── demo/
            └── app_studio.py
```

> Các lệnh bên dưới nên được chạy từ **thư mục gốc project**.

Ví dụ trên Windows:

```powershell
cd D:\Project\Zalo\vietnamese-image-captioning
```

---

# 2. Cài đặt môi trường

## 2.1. Tạo virtual environment

Ví dụ:

```powershell
python -m venv myenv
```

Kích hoạt:

```powershell
.\myenv\Scripts\Activate.ps1
```

Nếu project của bạn đã có môi trường `myenv` thì chỉ cần kích hoạt môi trường đó.

## 2.2. Cài dependencies

Nếu repository có `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

Evaluation sử dụng `pycocoevalcap` để tính BLEU và CIDEr:

```powershell
python -m pip install pycocoevalcap
```

Để vẽ loss:

```powershell
python -m pip install matplotlib
```

Kiểm tra PyTorch và CUDA:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

# 3. Chuẩn bị dữ liệu KTVIC

Script:

```text
scripts/prepare_data.py
```

Script này thực hiện kiểm toán và chuẩn bị dữ liệu, tạo các split xử lý, vocabulary và báo cáo dữ liệu.

Các giá trị mặc định:

```text
seed          = 42
val_ratio     = 0.10
raw_dir       = data/raw
processed_dir = data/processed
images_dir    = data/images
```

## 3.1. Chạy preprocessing

```powershell
python scripts/prepare_data.py
```

Có thể chỉ định thư mục:

```powershell
python scripts/prepare_data.py `
  --raw-dir data/raw `
  --processed-dir data/processed `
  --images-dir data/images
```

Nếu cần truyền file JSON nguồn cụ thể:

```powershell
python scripts/prepare_data.py `
  --train-json <duong_dan_train_json> `
  --test-json <duong_dan_test_json>
```

Một số option khác:

```text
--seed
--val-ratio
--download-missing
--verify-only
```

Ví dụ chỉ kiểm tra dữ liệu:

```powershell
python scripts/prepare_data.py --verify-only
```

Sau khi hoàn tất, project cần có tối thiểu:

```text
data/processed/train.jsonl
data/processed/val.jsonl
data/processed/test.jsonl
data/processed/vocab.json
data/processed/data_report.json
```

---

# 4. Trích xuất ResNet50 features

Các config hiện tại sử dụng:

```yaml
data:
  feature_dir: data/features
```

Do đó nên trích xuất feature trước khi train để không phải chạy ResNet50 lặp lại ở mỗi epoch.

Script:

```text
scripts/extract_features.py
```

Encoder sử dụng:

```text
ResNet50 pretrained
freeze_backbone = True
```

Mỗi ảnh được lưu thành một file `.pt` chứa:

```text
global
spatial
```

và feature được lưu ở `float16`.

## 4.1. Train features

```powershell
python scripts/extract_features.py `
  --jsonl data/processed/train.jsonl `
  --out-dir data/features
```

## 4.2. Validation features

```powershell
python scripts/extract_features.py `
  --jsonl data/processed/val.jsonl `
  --out-dir data/features
```

## 4.3. Test features

```powershell
python scripts/extract_features.py `
  --jsonl data/processed/test.jsonl `
  --out-dir data/features
```

Có thể tăng/giảm batch size:

```powershell
python scripts/extract_features.py `
  --jsonl data/processed/train.jsonl `
  --out-dir data/features `
  --batch-size 64 `
  --num-workers 4
```

Script tự động dùng CUDA nếu GPU khả dụng.

---

# 5. Cấu hình training

Config chung nằm tại:

```text
configs/base.yaml
```

Config hiện tại:

```yaml
project: ktvic-image-captioning
seed: 42

data:
  train: data/processed/train.jsonl
  val: data/processed/val.jsonl
  test: data/processed/test.jsonl
  vocab: data/processed/vocab.json
  feature_dir: data/features

encoder:
  architecture: resnet50
  pretrained: true
  freeze_backbone: true
  encoder_dim: 2048

training:
  batch_size: 128
  epochs: 20
  num_workers: 4
  amp: false
  learning_rate: 0.0005
  weight_decay: 0.0001
  gradient_clip_norm: 1.0
  early_stopping_patience: 5
  device: auto
  checkpoint_root: checkpoints

generation:
  max_new_tokens: 40
  batch_size: 32
  device: auto
```

> Có thể chỉnh trực tiếp YAML hoặc override một số tham số bằng CLI.

---

# 6. Train model

Script training:

```text
scripts/train_model.py
```

Hiện tại script hỗ trợ đúng 3 model:

```text
lstm
attention_lstm
transformer
```

## 6.1. Smoke test trước khi train

Nên chạy smoke test để kiểm tra dataset, model và forward/backward trước:

```powershell
python scripts/train_model.py --model lstm --smoke-test
```

```powershell
python scripts/train_model.py --model attention_lstm --smoke-test
```

```powershell
python scripts/train_model.py --model transformer --smoke-test
```

Smoke test:

- dùng batch size `2`
- `num_workers = 0`
- chạy 1 train batch
- chạy 1 validation batch
- **không lưu checkpoint**

---

## 6.2. Train CNN + LSTM

Config riêng:

```text
configs/lstm.yaml
```

Kiến trúc decoder:

```yaml
embedding_dim: 256
hidden_dim: 512
num_layers: 1
dropout: 0.3
```

Train:

```powershell
python scripts/train_model.py --model lstm
```

Checkpoint được lưu dưới:

```text
checkpoints/lstm/
```

Training history:

```text
results/training_curves/lstm_history.json
```

---

## 6.3. Train CNN + LSTM + Attention

Config:

```text
configs/attention_lstm.yaml
```

Decoder:

```yaml
embedding_dim: 256
hidden_dim: 512
attention_dim: 256
dropout: 0.3
```

Model sử dụng spatial features.

Train:

```powershell
python scripts/train_model.py --model attention_lstm
```

Checkpoint:

```text
checkpoints/attention_lstm/
```

History:

```text
results/training_curves/attention_lstm_history.json
```

---

## 6.4. Train CNN + Transformer Decoder

Config:

```text
configs/transformer.yaml
```

Decoder:

```yaml
d_model: 512
nhead: 8
num_layers: 4
dim_feedforward: 2048
dropout: 0.1
```

Model sử dụng spatial features.

Train:

```powershell
python scripts/train_model.py --model transformer
```

Checkpoint:

```text
checkpoints/transformer/
```

History:

```text
results/training_curves/transformer_history.json
```

---

# 7. Override tham số training

`train_model.py` cho phép override:

```text
--batch-size
--epochs
--seed
--device
```

Ví dụ:

```powershell
python scripts/train_model.py `
  --model lstm `
  --batch-size 64 `
  --epochs 30 `
  --device cuda
```

Đổi seed:

```powershell
python scripts/train_model.py `
  --model transformer `
  --seed 123
```

Có thể truyền config khác:

```powershell
python scripts/train_model.py `
  --model lstm `
  --config configs/lstm.yaml
```

> Thông thường project sẽ tự load config theo tên model; `--config` hữu ích khi muốn dùng file config tùy chỉnh.

---

# 8. Resume training

Script hỗ trợ:

```text
--resume
```

Ví dụ:

```powershell
python scripts/train_model.py `
  --model lstm `
  --resume checkpoints/lstm/<checkpoint>.pt
```

Hãy thay `<checkpoint>.pt` bằng checkpoint thực tế muốn tiếp tục.

Khi không dùng `--resume`, script tránh ghi đè training history/checkpoint cũ.

Nếu thực sự muốn train lại và cho phép ghi đè:

```powershell
python scripts/train_model.py `
  --model lstm `
  --overwrite-checkpoints
```

> Cẩn thận với option này vì checkpoint/history hiện có có thể bị thay thế theo logic của training engine.

---

# 9. Vẽ training loss

Sau training, history được lưu tại:

```text
results/training_curves/<model>_history.json
```

Ví dụ LSTM:

```powershell
python scripts/plot_loss.py `
  --history results/training_curves/lstm_history.json
```

Attention LSTM:

```powershell
python scripts/plot_loss.py `
  --history results/training_curves/attention_lstm_history.json
```

Transformer:

```powershell
python scripts/plot_loss.py `
  --history results/training_curves/transformer_history.json
```

Lưu ảnh riêng:

```powershell
python scripts/plot_loss.py `
  --history results/training_curves/lstm_history.json `
  --out results/training_curves/lstm_loss.png `
  --no-show
```

Script cũng có thể đọc log terminal cũ:

```powershell
python scripts/plot_loss.py --log train_log.txt
```

---

# 10. Evaluate model

Script:

```text
scripts/evaluate_models.py
```

Các metric:

- BLEU-1
- BLEU-2
- BLEU-3
- BLEU-4
- CIDEr

Metric được tính ở mức corpus bằng `pycocoevalcap`.

Project giữ tokenizer tiếng Việt nhất quán với vocabulary/preprocessing thay vì dùng PTBTokenizer tiếng Anh.

## Lưu ý quan trọng về encoder

Training hiện dùng precomputed features trong:

```text
data/features
```

Khi evaluate từ ảnh thật, `evaluate_models.py` phát hiện `feature_dir` và khôi phục:

```text
ResNet50 ImageNet V2
```

thay vì giữ encoder random được tạo tạm bởi factory.

Điều này rất quan trọng để kết quả evaluation tương ứng với feature encoder đã dùng khi train.

---

## 10.1. Evaluate LSTM trên validation

```powershell
python scripts/evaluate_models.py `
  --model lstm `
  --split val `
  --checkpoint checkpoints/lstm/best.pt `
  --device cuda
```

---

## 10.2. Evaluate Attention LSTM

```powershell
python scripts/evaluate_models.py `
  --model attention_lstm `
  --split val `
  --checkpoint checkpoints/attention_lstm/best.pt `
  --device cuda
```

---

## 10.3. Evaluate Transformer

```powershell
python scripts/evaluate_models.py `
  --model transformer `
  --split val `
  --checkpoint checkpoints/transformer/best.pt `
  --device cuda
```

---

# 11. Evaluation trên test set

Script cố ý không cho dùng test split một cách vô tình.

Muốn evaluate test phải thêm:

```text
--allow-test
```

Ví dụ:

```powershell
python scripts/evaluate_models.py `
  --model lstm `
  --split test `
  --allow-test `
  --checkpoint checkpoints/lstm/best.pt `
  --device cuda
```

Tương tự:

```powershell
python scripts/evaluate_models.py `
  --model attention_lstm `
  --split test `
  --allow-test `
  --checkpoint checkpoints/attention_lstm/best.pt `
  --device cuda
```

```powershell
python scripts/evaluate_models.py `
  --model transformer `
  --split test `
  --allow-test `
  --checkpoint checkpoints/transformer/best.pt `
  --device cuda
```

Khuyến nghị:

```text
Trong quá trình development: dùng val.
Chỉ dùng test cho lần đánh giá cuối cùng.
```

---

# 12. Các option evaluation

Các option hỗ trợ:

```text
--model
--split
--allow-test
--checkpoint
--batch-size
--max-new-tokens
--device
--output-prefix
```

Ví dụ:

```powershell
python scripts/evaluate_models.py `
  --model transformer `
  --split val `
  --checkpoint checkpoints/transformer/best.pt `
  --batch-size 16 `
  --max-new-tokens 40 `
  --device cuda `
  --output-prefix transformer_val_run2
```

`--device` nhận:

```text
auto
cpu
cuda
```

---

# 13. Output evaluation

Predictions:

```text
results/predictions/<output-prefix>.jsonl
```

Metrics:

```text
results/metrics/<output-prefix>.json
```

Ví dụ:

```text
results/predictions/lstm_val.jsonl
results/metrics/lstm_val.json
```

Nếu file output đã tồn tại, evaluator **không ghi đè**.

Hãy dùng prefix mới:

```powershell
python scripts/evaluate_models.py `
  --model lstm `
  --split val `
  --checkpoint checkpoints/lstm/best.pt `
  --output-prefix lstm_val_run2
```

---

# 14. Trích xuất CLIP features

Project có script:

```text
scripts/extract_clip_feature.py
```

Mặc định sử dụng:

```text
openai/clip-vit-base-patch16
```

và lấy hidden state của **lớp áp chót**.

Output mặc định:

```text
data/clip_features/train.pt
data/clip_features/val.pt
data/clip_features/test.pt
```

Chạy trên Windows:

```powershell
python scripts/extract_clip_feature.py `
  --root "D:\Project\Zalo\vietnamese-image-captioning"
```

Hoặc chỉ một số split:

```powershell
python scripts/extract_clip_feature.py `
  --root "D:\Project\Zalo\vietnamese-image-captioning" `
  --splits train val
```

Tùy chỉnh:

```powershell
python scripts/extract_clip_feature.py `
  --root "D:\Project\Zalo\vietnamese-image-captioning" `
  --clip_model openai/clip-vit-base-patch16 `
  --batch_size 64 `
  --num_workers 2
```

> Bộ `scripts` được cung cấp hiện **không chứa script train CLIP + BARTpho + SCST**, vì vậy README không đưa ra lệnh train cho model này. Web app vẫn có thể inference nếu checkpoint tương thích đã tồn tại, ví dụ `checkpoints/clip_bartpho/best_scst.pt`.

---

# 15. Chạy web app caption.studio

Web app sử dụng FastAPI backend và giao diện HTML/CSS/JavaScript.

File chạy:

```text
src/image_captioning/demo/app_studio.py
```

Nếu có requirements riêng:

```powershell
python -m pip install -r requirements-studio.txt
```

Khởi động app:

```powershell
python src/image_captioning/demo/app_studio.py
```

Sau đó mở:

```text
http://127.0.0.1:8502
```

App hỗ trợ các model/checkpoint:

```text
CNN + LSTM
checkpoints/lstm/best.pt

CNN + LSTM + Attention
checkpoints/attention_lstm/best.pt

CNN + Transformer Decoder
checkpoints/transformer/best.pt

CLIP ViT + BARTpho + SCST
checkpoints/clip_bartpho/best_scst.pt
```

Nếu một checkpoint không tồn tại thì model tương ứng sẽ không inference được.

---

# 16. Gemini API

Gemini là phần tùy chọn dùng để rewrite caption.

Nếu app đọc `.env`, có thể cấu hình:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=your_available_gemini_model
```

Không có Gemini API key, phần Deep Learning image captioning vẫn có thể hoạt động; chỉ chức năng rewrite bằng Gemini bị ảnh hưởng.

> Không commit `.env` hoặc API key lên GitHub.

Nên thêm vào `.gitignore`:

```gitignore
.env
```

---

# 17. Chia sẻ web cho máy khác bằng Cloudflare Tunnel

Trước tiên giữ app đang chạy:

```powershell
python src/image_captioning/demo/app_studio.py
```

Kiểm tra:

```text
http://127.0.0.1:8502
```

Trên máy hiện tại, `cloudflared.exe` nằm tại:

```text
C:\Program Files (x86)\cloudflared\cloudflared.exe
```

Mở PowerShell thứ hai:

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8502
```

Cloudflare sẽ trả về URL dạng:

```text
https://<random-name>.trycloudflare.com
```

Gửi URL thực tế này cho người khác để test.

## Lưu ý

- Máy host phải bật.
- FastAPI phải tiếp tục chạy.
- `cloudflared` phải tiếp tục chạy.
- Máy host phải có Internet.
- URL Quick Tunnel có thể thay đổi mỗi lần chạy lại.

---

# 18. Bảo mật khi public app

Quick Tunnel tạo URL Internet công khai nhưng **không tự tạo authentication**.

Trước khi chia sẻ rộng rãi nên:

- Giữ Gemini API key ở backend.
- Không trả API key về frontend.
- Không commit `.env`.
- Bảo vệ/vô hiệu hóa API cho phép thay đổi Gemini key khi public.
- Bảo vệ endpoint quản trị/cache.
- Giới hạn kích thước và loại file upload.
- Giới hạn request/inference đồng thời để tránh hết VRAM.
- Không tải checkpoint không tin cậy.
- Chỉ public rộng rãi sau khi đã có authentication/rate limiting phù hợp.

---

# 19. Luồng chạy đầy đủ

Một workflow điển hình:

```text
Raw KTVIC data
      |
      v
prepare_data.py
      |
      +--> train.jsonl
      +--> val.jsonl
      +--> test.jsonl
      +--> vocab.json
      +--> data_report.json
      |
      v
extract_features.py
      |
      v
data/features/*.pt
      |
      v
train_model.py
      |
      +--> checkpoints/<model>/
      +--> results/training_curves/
      |
      v
evaluate_models.py
      |
      +--> results/predictions/
      +--> results/metrics/
      |
      v
app_studio.py
      |
      v
http://127.0.0.1:8502
```

---

# 20. Quick start

Nếu dữ liệu đã được chuẩn bị và chưa có feature cache:

```powershell
python scripts/extract_features.py --jsonl data/processed/train.jsonl --out-dir data/features
python scripts/extract_features.py --jsonl data/processed/val.jsonl --out-dir data/features
```

Train LSTM:

```powershell
python scripts/train_model.py --model lstm
```

Evaluate:

```powershell
python scripts/evaluate_models.py `
  --model lstm `
  --split val `
  --checkpoint checkpoints/lstm/best.pt `
  --device cuda
```

Chạy app:

```powershell
python src/image_captioning/demo/app_studio.py
```

Mở:

```text
http://127.0.0.1:8502
```

---

# 21. Troubleshooting

## `CUDA is not available`

Kiểm tra:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Nếu `False`, kiểm tra lại phiên bản PyTorch/CUDA/driver.

---

## Không tìm thấy feature

Kiểm tra:

```text
data/features/
```

Nếu chưa có, chạy lại:

```powershell
python scripts/extract_features.py `
  --jsonl data/processed/train.jsonl `
  --out-dir data/features
```

và tương tự cho validation.

---

## Vocabulary hash mismatch

Evaluator kiểm tra SHA256 của:

```text
data/processed/vocab.json
```

với vocabulary dùng lúc train.

Không nên evaluate checkpoint với một `vocab.json` khác.

---

## Data report fingerprint mismatch

Evaluator cũng kiểm tra:

```text
data/processed/data_report.json
```

Nếu dữ liệu được preprocessing lại sau khi train, fingerprint có thể khác checkpoint.

Hãy dùng đúng dataset/preprocessing tương ứng với checkpoint.

---

## Output evaluation đã tồn tại

Dùng:

```text
--output-prefix
```

Ví dụ:

```powershell
python scripts/evaluate_models.py `
  --model lstm `
  --split val `
  --checkpoint checkpoints/lstm/best.pt `
  --output-prefix lstm_val_v2
```

---

## `cloudflared` is not recognized

Chạy bằng full path:

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" --version
```

Sau đó:

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8502
```

---

# 22. Ghi chú về reproducibility

Training script lưu fingerprint của:

- vocabulary
- data report
- model config

vào checkpoint.

Evaluator kiểm tra lại các fingerprint này để hạn chế trường hợp vô tình evaluate checkpoint với vocabulary hoặc dataset khác.

Khi so sánh các model, nên dùng:

- cùng split
- cùng preprocessing
- cùng vocabulary
- cùng `max_new_tokens`
- cùng metric implementation

---

# 23. Tóm tắt command

### Prepare data

```powershell
python scripts/prepare_data.py
```

### Extract ResNet50 features

```powershell
python scripts/extract_features.py --jsonl data/processed/train.jsonl --out-dir data/features
python scripts/extract_features.py --jsonl data/processed/val.jsonl --out-dir data/features
python scripts/extract_features.py --jsonl data/processed/test.jsonl --out-dir data/features
```

### Train

```powershell
python scripts/train_model.py --model lstm
python scripts/train_model.py --model attention_lstm
python scripts/train_model.py --model transformer
```

### Evaluate validation

```powershell
python scripts/evaluate_models.py --model lstm --split val --checkpoint checkpoints/lstm/best.pt --device cuda
python scripts/evaluate_models.py --model attention_lstm --split val --checkpoint checkpoints/attention_lstm/best.pt --device cuda
python scripts/evaluate_models.py --model transformer --split val --checkpoint checkpoints/transformer/best.pt --device cuda
```

### Run app

```powershell
python src/image_captioning/demo/app_studio.py
```

### Public tunnel

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8502
```

---

## License

Thêm thông tin license của project tại đây nếu repository được public.
