# Báo cáo tổng kết dự án

**Đề tài** — Hệ thống Vietnamese Image Captioning tích hợp biên tập nội dung bằng Gemini

**Phạm vi đối chiếu** — Mã nguồn tại commit `fa92621` và các dữ liệu, checkpoint, kết quả có trong workspace ngày 06/12/2026.

## Tóm tắt

Dự án xây dựng bốn kiến trúc sinh chú thích ảnh tiếng Việt trên KTVIC và tích hợp chúng vào ứng dụng web `caption.studio`. Tập dữ liệu sau xử lý có 4.325 ảnh và 21.625 chú thích. Trong ba mô hình CNN có kết quả trên cùng tập validation, Attention LSTM đạt CIDEr cao nhất (0,810143) và LSTM có thời gian suy luận trung bình theo batch thấp nhất (11,32 ms/ảnh). Trên tập test, CLIP + BARTpho sau SCST đạt CIDEr 1,324380, tăng 0,187997 so với checkpoint trước SCST khi cùng dùng beam size 4. Việc xếp hạng cả bốn kiến trúc cần một lượt đánh giá chung trên cùng split, cấu hình sinh và quy tắc chấm điểm.

Ứng dụng hỗ trợ sinh chú thích tại máy chủ, đối chiếu bốn kết quả trên cùng ảnh, biên tập bằng Gemini và xuất nội dung. FastAPI thử nạp trước bốn mô hình khi khởi động. Chế độ so sánh chạy suy luận lần lượt để kiểm soát bộ nhớ và hiển thị thời gian riêng của từng mô hình.

## Chương 1. Giới thiệu và mục tiêu dự án

Image Captioning nhận ảnh làm đầu vào và sinh một câu mô tả nội dung như đối tượng, hành động, số lượng hoặc quan hệ không gian. Một ảnh có thể được mô tả theo nhiều cách đều hợp lý. Tiếng Việt đặt thêm yêu cầu xử lý dấu thanh, Unicode và ranh giới giữa âm tiết với từ. KTVIC cung cấp năm câu tham chiếu cho mỗi ảnh, giúp việc đánh giá tự động bao quát nhiều cách diễn đạt.

Dự án theo đuổi hai mục tiêu:

- **Nghiên cứu.** Dùng CNN + LSTM làm đường cơ sở, khảo sát attention theo vùng ảnh và Transformer Decoder, rồi đánh giá mô hình CLIP + BARTpho trước và sau tinh chỉnh với SCST.
- **Ứng dụng.** Cung cấp một quy trình từ ảnh đến bản nháp bài viết. Người dùng chọn mô hình, kiểm tra chú thích gốc, chỉnh sửa trực tiếp hoặc nhờ Gemini viết lại và đề xuất hashtag trước khi sao chép hoặc tải xuống.

Luồng nghiên cứu đi từ `scripts/` và `configs/` đến các mô-đun dữ liệu, mô hình, huấn luyện và đánh giá trong `src/image_captioning/`. Kết quả được lưu ở `results/` và `eval_results/`. Ứng dụng chính nằm trong `src/image_captioning/demo/`. Hai PDF trong `reports/` là bản nháp trước khi xác minh kết quả. Các số liệu trong báo cáo này được đối chiếu với JSON, JSONL và checkpoint trong workspace. [Bản khung báo cáo](reports/report.pdf) · [Bản nháp trình bày](reports/slides.pdf)

## Chương 2. Dữ liệu và tiền xử lý

### 2.1. Nguồn dữ liệu và phân chia tập

Pipeline đọc annotation KTVIC theo cấu trúc kiểu COCO, nối `annotations[].image_id` với `images[].id` và kiểm tra tính hợp lệ của ID, tên tệp, caption và ảnh. Dữ liệu nguồn có 3.769 ảnh train (18.845 chú thích) và 558 ảnh test (2.790 chú thích). Kiểm toán phát hiện hai ảnh phía train, ID 3589 và 7511, trùng SHA-256 với ảnh test tương ứng ID 1335 và 507. Pipeline giữ test gốc, loại hai ảnh này và 10 chú thích của chúng khỏi tập dùng để tách train/validation. [KTVIC trên Hugging Face](https://huggingface.co/datasets/ThucPD/KTVIC) · [Mã chuẩn bị dữ liệu](src/image_captioning/data/prepare_ktvic.py) · [Báo cáo kiểm toán dữ liệu](data/processed/data_report.json)

Pipeline gom các ảnh train còn lại theo SHA-256, xáo trộn nhóm với seed 42 và chọn số ảnh validation gần tỷ lệ yêu cầu 10% nhất trong các phương án giữ nguyên nhóm. Tỷ lệ thực tế là 377/3.767, khoảng 10,008%. Kiểm toán sau xử lý ghi nhận không có ảnh trùng giữa các tập theo ID, đường dẫn hoặc SHA-256. Kết quả kiểm toán nhận diện trùng lặp theo nội dung tệp giống hệt nhau. [Báo cáo kiểm toán dữ liệu](data/processed/data_report.json)

| Tập sau xử lý | Số ảnh | Số chú thích | Chú thích/ảnh | Độ dài trung bình (token) | OOV theo số lượt token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3.390 | 16.950 | 5 | 12,74 | 0/215.943 (0%) |
| Validation | 377 | 1.885 | 5 | 12,85 | 99/24.228 (0,409%) |
| Test | 558 | 2.790 | 5 | 12,12 | 57/33.827 (0,169%) |
| Tổng | **4.325** | **21.625** | **5** | — | — |

Ba tệp JSONL chứa một bản ghi mỗi ảnh với `image_id`, `image_filename`, `image_path`, `original_split`, `annotation_ids` và danh sách `captions`. Khi huấn luyện có giám sát, chế độ `caption` trải mỗi ảnh thành năm mẫu ảnh–câu. Khi đánh giá, chế độ `image` trả mỗi ảnh một lần cùng năm câu tham chiếu. [Dataset và collator](src/image_captioning/data/dataset.py) · [Tập train](data/processed/train.jsonl) · [Tập validation](data/processed/val.jsonl) · [Tập test](data/processed/test.jsonl)

### 2.2. Chuẩn hóa văn bản và từ điển

- Caption lấy từ trường `caption`. Trường `segment_caption` phục vụ kiểm toán. Pipeline chuẩn hóa Unicode NFC, bỏ BOM và ký tự điều khiển ngoài nhóm khoảng trắng, gom khoảng trắng và giữ nguyên chữ hoa, dấu thanh và dấu câu. Tokenizer của ba kiến trúc CNN tách theo khoảng trắng ở mức âm tiết và giữ dấu câu gắn với token.
- Từ điển được xây duy nhất từ `train.jsonl` với `min_freq=1`. Token được sắp theo tần suất giảm dần, sau đó theo chuỗi token khi đồng hạng. Từ điển có **1.752 mục**, gồm `<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3`. Caption train dài tối đa 31 token trước khi thêm BOS/EOS.
- Collator thêm padding theo độ dài lớn nhất trong batch và dịch chuỗi một vị trí để tạo đầu vào teacher forcing và đích dự đoán. Nhánh CLIP + BARTpho dùng tokenizer của checkpoint BARTpho. `CaptionCollator` của nhánh này hỗ trợ cắt ở 48 token theo mặc định và đổi nhãn PAD thành `-100` để loại khỏi loss.

[Tokenizer tiếng Việt](src/image_captioning/data/tokenizer_vi.py) · [Từ điển](data/processed/vocab.json) · [Dataset CLIP](src/image_captioning/data/clip_feature_dataset.py)

### 2.3. Tiền xử lý ảnh và trích xuất trước đặc trưng

| Nhánh | Tiền xử lý và encoder | Đặc trưng lưu trên đĩa | Tình trạng tại workspace |
| --- | --- | --- | --- |
| ResNet50 | Ảnh RGB, preset ImageNet V2. Resize cạnh ngắn 232 px, center crop 224 × 224, chuẩn hóa theo mean/std ImageNet. Backbone đóng băng, bỏ pooling và classifier gốc. | Một tệp `data/features/<image_id>.pt` mỗi ảnh, `float16`. Vector global `[2048]` từ average pooling và lưới spatial `[49, 2048]` từ feature map 7 × 7. Dataset đọc đặc trưng cần thiết và chuyển về `float32`. | 3.767 tệp tương ứng toàn bộ train và validation. Đánh giá CNN theo script chính đọc ảnh gốc, nên có thể chấm test với ảnh và trọng số ImageNet V2 hiện diện. |
| CLIP ViT-B/16 | `CLIPImageProcessor` chuẩn bị ảnh RGB cho `openai/clip-vit-base-patch16`. Encoder ở chế độ eval, lấy hidden state lớp áp chót gồm một token CLS và 196 token patch. | Mỗi split một tệp `data/clip_features/<split>.pt`, tensor `[N,197,768]` kiểu `float16`, kèm danh sách ID ảnh và tên encoder. | Có đủ cache train, validation và test với lần lượt 3.390, 377 và 558 ảnh. |

Trích xuất trước giúp mỗi ảnh chỉ qua encoder một lần khi xây cache, dù mỗi lần huấn luyện có giám sát dùng đến năm cặp ảnh–caption. Lúc suy luận từ ảnh tải lên, web trích đặc trưng từ ảnh mới. Với CNN được huấn luyện bằng cache, script đánh giá và web khôi phục đúng ResNet50 ImageNet V2 vì factory lúc huấn luyện sử dụng encoder khởi tạo tạm để giữ cấu trúc checkpoint. [CNN encoder](src/image_captioning/models/cnn_encoder.py) · [Script cache ResNet50](scripts/extract_features.py) · [Script cache CLIP](scripts/extract_clip_feature.py) · [Bộ nạp web](src/image_captioning/demo/social_inference.py)

## Chương 3. Kiến trúc các mô hình nghiên cứu

### 3.1. CNN + LSTM

Vector ảnh 2.048 chiều qua hai phép chiếu tuyến tính độc lập và `tanh` để khởi tạo trạng thái ẩn và trạng thái ô nhớ của LSTM. Decoder có embedding 256 chiều, một tầng LSTM với 512 chiều ẩn, dropout 0,3 ở embedding và đầu ra, rồi chiếu mỗi trạng thái sang 1.752 logits. Tín hiệu ảnh truyền qua trạng thái hồi quy, phù hợp với đường cơ sở gọn. Phép pooling làm mất thông tin vị trí trực tiếp giữa các vùng ảnh. Decoder tại checkpoint có 5.022.424 tham số. [LSTM Decoder](src/image_captioning/models/lstm_decoder.py) · [Cấu hình LSTM](configs/lstm.yaml)

### 3.2. CNN + Attention LSTM

Decoder nhận 49 vector vùng ảnh và dùng trung bình của chúng để khởi tạo trạng thái LSTM. Tại mỗi bước, Bahdanau attention cộng hai phép chiếu của đặc trưng vùng và trạng thái ẩn trước đó, qua `tanh` rồi softmax theo vùng. Context vector là tổng có trọng số của các vector vùng, được nối với embedding token trước khi đi vào `LSTMCell`. Embedding có 256 chiều, trạng thái ẩn 512 chiều, attention 256 chiều và dropout 0,3. Mô hình có thể đổi vùng quan tâm theo từng token. Việc tính lại attention cho từng bước làm tăng khối lượng tính toán. Decoder tại checkpoint có 9.872.857 tham số. [Attention LSTM Decoder](src/image_captioning/models/attention_lstm_decoder.py) · [Cấu hình Attention LSTM](configs/attention_lstm.yaml)

### 3.3. CNN + Transformer

Decoder chiếu 49 vector vùng từ 2.048 xuống 512 chiều và cộng embedding vị trí ảnh học được. Token văn bản dùng encoding vị trí hình sin. Bốn tầng Transformer Decoder, mỗi tầng có 8 head, feed-forward 2.048 chiều và dropout 0,1, dùng causal self-attention kèm padding mask để mô hình hóa tiền tố. Cross-attention đưa thông tin từ vùng ảnh vào từng bước dự đoán. Lớp đầu ra chia sẻ trọng số với embedding token. Checkpoint validation có giới hạn positional encoding 64 vị trí và decoder có 18.895.360 tham số. [Transformer Decoder](src/image_captioning/models/transformer_decoder.py) · [Cấu hình Transformer](configs/transformer.yaml)

### 3.4. CLIP ViT + BARTpho và tinh chỉnh SCST

`ClipBartpho` áp dụng LayerNorm rồi chiếu token ảnh CLIP từ 768 sang 768 chiều. Token ảnh được truyền dưới dạng `encoder_outputs`, để BARTpho decoder cross-attend trực tiếp vào ảnh. Nhánh BARTpho encoder được bỏ qua trong forward. Checkpoint dùng `vinai/bartpho-syllable-base`. Phương thức `set_stage("warmup")` mở LayerNorm/chiếu ảnh và các lớp cross-attention cùng LayerNorm tương ứng trong decoder. Chế độ `full` mở toàn bộ decoder, bao gồm embedding dùng chung. Khi giải mã, mô hình khởi đầu bằng EOS của tokenizer, mặc định beam size 4, giới hạn `max_length=40` và chặn lặp 3-gram. [Mô hình CLIP + BARTpho](src/image_captioning/models/clip_bartpho.py)

Checkpoint giai đoạn trước SCST ghi batch size 32, tối đa 15 epoch, warmup 2 epoch, learning rate `1e-3` cho phép chiếu và `5e-5` cho BARTpho, weight decay 0,01 và patience 3. Đây là metadata của lần train gốc. Mã hiện tại có forward với nhãn, collator và các chế độ mở tham số. Điểm khởi đầu tái lập được từ mã hiện tại là checkpoint trước SCST, vì workspace thiếu vòng lặp huấn luyện có giám sát ban đầu.

Script tinh chỉnh trong `training/train_clip_bartpho.py` nạp checkpoint trước SCST, lấy mẫu mặc định **5 câu cho mỗi ảnh** và tính reward CIDEr-D trên các tham chiếu train. Reward dùng TF-IDF của n-gram bậc 1–4, có clipping mức khớp và phạt chênh lệch độ dài với `sigma=6`. Với mỗi câu, baseline là trung bình reward của 4 câu còn lại trên cùng ảnh. Advantage bằng reward của câu trừ baseline. Loss REINFORCE lấy tổng âm của advantage nhân log-probability các token đích, bỏ PAD và chia theo số token hợp lệ. Cách lấy baseline theo các mẫu còn lại là biến thể của SCST, trong khi công trình gốc lấy đầu ra của thủ tục suy luận làm baseline. [Script SCST](src/image_captioning/training/train_clip_bartpho.py) · [Rennie và cộng sự, Self-Critical Sequence Training](https://arxiv.org/abs/1612.00563)

Mặc định mã SCST dùng batch 8 ảnh, tối đa 6 epoch, tối đa 40 token theo tham số `max_length`, AdamW với learning rate `1e-5` cho LayerNorm/chiếu và `5e-6` cho decoder, weight decay 0, gradient clipping 1,0 và patience 5. Vòng train tắt dropout để việc lấy mẫu và tính log-probability dùng cùng chính sách. Validation dùng beam size 3, theo dõi CIDEr và BLEU-4, chỉ lưu khi CIDEr tăng so với tốt nhất trước đó và dừng sớm theo tiêu chí này. `best_scst.pt` sao chép `args` từ checkpoint đầu vào, do đó các giá trị SCST nêu trên là mặc định của script. Không có log xác nhận tùy chọn ghi đè hay epoch SCST được chọn của checkpoint đã lưu. [Script SCST](src/image_captioning/training/train_clip_bartpho.py)

### 3.5. Cấu hình huấn luyện ba mô hình CNN

Engine chung dùng teacher forcing, cross-entropy theo token hợp lệ (bỏ PAD, tính EOS), AdamW, gradient clipping 1,0, seed 42 và early stopping sau 5 epoch validation loss không cải thiện. AMP được tắt trong ba checkpoint. Train và validation dùng đặc trưng đã trích xuất trước. `best.pt` chọn theo validation loss, `last.pt` ghi trạng thái gần nhất. Checkpoint giữ hash từ điển và báo cáo dữ liệu để đối chiếu khi resume hoặc đánh giá. [Engine huấn luyện](src/image_captioning/engine/train.py) · [Cấu hình chung](configs/base.yaml)

| Mô hình | Batch | Epoch tối đa | Learning rate | Weight decay | Workers | Epoch tốt nhất / epoch cuối | Validation loss tốt nhất |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN + LSTM | 128 | 20 | 5e-4 | 1e-4 | 4 | 12 / 17 | 1,819830 |
| CNN + Attention LSTM | 128 | 20 | 5e-4 | 1e-4 | 4 | 8 / 13 | 1,957929 |
| CNN + Transformer | 64 | 30 | 2e-4 | 1e-2 | 0 | 4 / 9 | 1,903637 |

Bảng lấy từ `model_config`, `best.pt` và `last.pt`. Epoch đã được chuyển từ chỉ số bắt đầu ở 0 sang số thứ tự bắt đầu ở 1. Checkpoint Transformer còn ghi thiết bị CUDA, warmup 500 bước, cosine scheduler và label smoothing 0,1. CLI chung hiện tại kế thừa mặc định batch 128, 20 epoch, learning rate `5e-4` và weight decay `1e-4` từ YAML. Engine chung hiện tại thiếu các tùy chọn warmup/cosine và label smoothing của lần chạy này. Luồng Transformer riêng còn trong mã và xuất checkpoint decoder-only với schema riêng. Các giá trị loss trong bảng được giữ theo từng lần chạy, đặc biệt khi mục tiêu loss của Transformer có label smoothing. `results/training_curves/` hiện chưa có history của ba lượt train trong bảng. `checkpoints/history.json` thuộc lượt Transformer decoder-only ở mục 4.4. [CLI huấn luyện chung](scripts/train_model.py) · [Luồng Transformer riêng](src/image_captioning/training/train_transformer.py)

## Chương 4. Thực nghiệm và đánh giá kết quả

### 4.1. Giao thức đánh giá

Mỗi ảnh có một dự đoán và năm tham chiếu. Cả hai bộ chấm chính dùng `pycocoevalcap` để tính BLEU-1 đến BLEU-4 ở mức corpus và CIDEr. BLEU đo mức khớp n-gram với các câu tham chiếu và có điều chỉnh cho độ dài. CIDEr dùng trọng số TF-IDF để đo độ tương đồng với đồng thuận giữa các câu tham chiếu. Bảng giữ thang điểm gốc của JSON.

| Nhóm kết quả | Tập và số ảnh | Chuẩn hóa trước khi chấm | Giải mã |
| --- | --- | --- | --- |
| Ba CNN | Validation, 377 ảnh | Tokenizer tiếng Việt dùng cùng chiến lược với vocab, giữ hoa/thường và dấu câu gắn token | Greedy theo tiền tố, tối đa 40 token mới |
| CLIP + BARTpho trước/sau SCST | Test, 558 ảnh | Chuyển chữ thường, gom khoảng trắng, giữ dấu câu | Beam size 4, `max_length=40` mặc định |

SHA-256 của ba CNN checkpoint, vocab và báo cáo dữ liệu tại workspace khớp metadata trong metrics validation. Với CLIP, hai tệp dự đoán có cùng 558 bộ tham chiếu và khớp `test.jsonl` theo thứ tự. Metrics CLIP lưu split và beam size. Việc xác minh đến cấp hash checkpoint cho nhóm này cần bổ sung metadata vào lần chạy kế tiếp. [Bộ chấm CNN](scripts/evaluate_models.py) · [Bộ chấm CLIP](src/image_captioning/evaluation/eval_clip_bartpho.py)

### 4.2. Bảng điểm và thời gian suy luận

| Mô hình / biến thể | Tập | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr | Trung bình (ms/ảnh) | Trung vị (ms/ảnh) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN + LSTM | Val | 0,647819 | 0,505476 | 0,393163 | **0,307970** | 0,787505 | **11,32** | **6,95** |
| CNN + Attention LSTM | Val | **0,649231** | **0,508500** | **0,394305** | 0,307710 | **0,810143** | 17,66 | 16,00 |
| CNN + Transformer | Val | 0,644951 | 0,500865 | 0,389620 | 0,307778 | 0,786953 | 18,24 | 16,91 |
| CLIP + BARTpho trước SCST | Test | 0,705500 | 0,574525 | 0,460058 | 0,371378 | 1,136383 | Chưa ghi | Chưa ghi |
| CLIP + BARTpho sau SCST | Test | **0,744565** | **0,611320** | **0,491462** | **0,396133** | **1,324380** | Chưa ghi | Chưa ghi |

Thời gian CNN được tổng hợp từ trường `inference_time_ms_batch_per_image` qua 377 dòng dự đoán mỗi mô hình. Bộ chấm đo `generate_batch` sau khi đưa tensor ảnh lên thiết bị, gồm encoder và giải mã, rồi chia thời gian cho số ảnh trong batch. Mẫu log có 47 nhóm 8 ảnh và một ảnh cuối. Thiết bị, thông số máy và cấu hình warm-up của phép đo thiếu trong log. Hai cột thời gian mô tả lượt chấm theo batch. API web dùng phép đo khác cho từng ảnh, bao gồm transform và đồng bộ CUDA. Các log CLIP chỉ lưu caption và tham chiếu, nên chưa có thời gian lịch sử để đối chiếu. [Dự đoán LSTM](results/predictions/lstm_val.jsonl) · [Dự đoán Attention LSTM](results/predictions/attention_lstm_val.jsonl) · [Dự đoán Transformer](results/predictions/transformer_val.jsonl) · [Dự đoán CLIP trước SCST](results/predictions/clip_bartpho_test.jsonl) · [Dự đoán CLIP sau SCST](results/predictions/clip_bartpho_scst_test.jsonl)

Nguồn điểm số gồm [LSTM validation](results/metrics/lstm_val.json), [Attention LSTM validation](results/metrics/attention_lstm_val.json), [Transformer validation](results/metrics/transformer_val.json), [CLIP trước SCST trên test](results/metrics/clip_bartpho_test.json) và [CLIP sau SCST trên test](results/metrics/clip_bartpho_scst_test.json).

### 4.3. Diễn giải kết quả và chọn mô hình

- **CNN + LSTM.** Thấp nhất về thời gian trung bình và trung vị trong lượt chấm CNN. Mô hình có BLEU-4 nhỉnh nhất trong ba CNN, với chênh lệch nhỏ hơn 0,0003. CIDEr thấp hơn Attention LSTM khoảng 0,022638. Đây là đường cơ sở hợp lý cho ưu tiên độ trễ trong lượt đo đã lưu.
- **CNN + Attention LSTM.** Dẫn đầu nhóm CNN về CIDEr và BLEU-1 đến BLEU-3, với thời gian trung vị 16,00 ms/ảnh. Trong validation, các tham chiếu của ảnh ID 2 đề cập ba chiếc thuyền. Caption Attention LSTM bắt được thuyền trên sông nhưng dự đoán một chiếc. Ví dụ này minh họa rằng điểm tổng hợp cao hơn vẫn có thể đi kèm lỗi đếm đối tượng.
- **CNN + Transformer.** CIDEr 0,786953 gần LSTM, với thời gian trung bình cao nhất trong ba CNN ở lượt chấm này. Decoder có dung lượng lớn hơn và dùng cross-attention theo vùng, nhưng điểm hiện có chưa cho thấy lợi ích về CIDEr ở cấu hình chạy đã lưu. Engine greedy gọi lại decoder trên toàn tiền tố ở mỗi bước, nên phép đo cũng phản ánh triển khai giải mã hiện tại.
- **CLIP + BARTpho + SCST.** Cả bốn BLEU đều tăng so với checkpoint trước SCST trên cùng test. CIDEr tăng **0,187997** (16,54% tương đối), BLEU-4 tăng **0,024755**. Với ảnh test ID 78, bản SCST đưa học sinh và tấm bia vào chú thích, trùng hai chi tiết chính trong các tham chiếu. Cả hai biến thể vẫn mô tả tàu ở ảnh test ID 30, nơi tham chiếu có chi tiết hòn đảo. Cải thiện trung bình cần được đọc cùng những lỗi cụ thể này.

Quy tắc xếp hạng của báo cáo là **CIDEr giảm dần, dùng BLEU-4 nếu CIDEr bằng nhau**, và chỉ áp dụng trong nhóm có giao thức chấm tương ứng. Theo đó, Attention LSTM đứng đầu nhóm CNN trên validation, còn CLIP + BARTpho sau SCST đứng đầu cặp CLIP trên test. Tiêu chí này phục vụ so sánh kết quả. Engine CNN hiện chọn epoch theo validation loss, script SCST lưu theo CIDEr, và web mặc định chọn `clip_scst` theo cấu hình cố định.

### 4.4. Kết quả Transformer từ luồng thử nghiệm riêng

`eval_results/metrics_test.json` ghi một phép đánh giá Transformer decoder-only trên 558 ảnh với `checkpoints/best.pt` ở gốc, decoder 5 tầng, beam size 3 và giới hạn 30 token. Luồng này hạ chữ thường, bỏ dấu câu và nhân điểm với 100 khi xuất. Kết quả lưu là BLEU-1 **66,500829**, BLEU-2 **52,594824**, BLEU-3 **40,854570**, BLEU-4 **32,077805**, CIDEr **89,276950** và ROUGE-L **51,871269**. Checkpoint 4 tầng của Studio dùng `checkpoints/transformer/best.pt`. [Kết quả Transformer decoder-only](eval_results/metrics_test.json) · [Mã đánh giá tương ứng](src/image_captioning/evaluation/eval_transformer.py)

## Chương 5. Thiết kế và triển khai hệ thống web

### 5.1. Kiến trúc tổng thể

FastAPI phục vụ giao diện và API từ cùng server. Trình duyệt tải HTML, CSS và JavaScript từ máy chủ, giữ ảnh xem trước và bản nháp trong phiên trang. Khi người dùng yêu cầu sinh caption, JavaScript gửi ảnh và cấu hình dạng multipart. FastAPI dùng Pillow để kiểm tra và giải mã sang RGB sau khi chỉnh hướng EXIF. Runner PyTorch trích đặc trưng và sinh chú thích. JavaScript hiển thị kết quả và cho phép gửi văn bản sang API Gemini nếu người dùng chọn biên tập. [FastAPI Studio](src/image_captioning/demo/app_studio.py) · [Runner suy luận](src/image_captioning/demo/social_inference.py) · [JavaScript Studio](src/image_captioning/demo/web/studio.js)

| Endpoint | Đầu vào và đầu ra chính |
| --- | --- |
| `GET /` | Phục vụ `index.html` với `Cache-Control: no-store`. |
| `GET /assets/{path}` | Phục vụ tài nguyên tĩnh từ `demo/web/`. |
| `GET /api/config` | Trả model ID, nhãn, đường dẫn mặc định, trạng thái tồn tại của checkpoint, danh sách phong cách, trạng thái có khóa Gemini và model ID. |
| `POST /api/caption` | Multipart `image` và `settings` là chuỗi JSON. Trả `kind`, `caption`, `ms`, `note`. |
| `POST /api/compare` | Cùng định dạng multipart. Trả mảng `results` với caption/thời gian hoặc lỗi tương ứng từng mô hình. Backend xử lý từng mô hình tuần tự trong cùng yêu cầu và trình duyệt nhận kết quả cùng lượt. |
| `POST /api/rewrite` | JSON chứa `caption`, `style`, `custom`, `count`, `tags_only`, `emoji`. Trả `caption` và mảng `hashtags`. |
| `POST /api/gemini/key` | Nhận JSON `api_key`, kiểm tra định dạng cơ bản và giữ trong môi trường của tiến trình. Trả `gemini_ready: true`. |
| `POST /api/cache/clear` | Xóa cache mô hình trong server và trả `ok: true`. Lượt suy luận sau nạp lại theo nhu cầu. |

Chế độ upload chấp nhận JPEG/PNG/WEBP ở cả trình duyệt và backend, với giới hạn 20 MiB và 25 megapixel mỗi ảnh. `settings` nhận `model`, `device` (`auto`, `cpu`, `cuda`), beam size 1–6, đường dẫn checkpoint riêng từng mô hình, vocab override và ID CLIP. Ba CNN với checkpoint engine chung luôn dùng greedy prefix. Beam size áp dụng cho CLIP và nhánh tương thích Transformer decoder-only. [Schema và xử lý upload](src/image_captioning/demo/app_studio.py) · [Các nhánh giải mã](src/image_captioning/demo/social_inference.py)

### 5.2. Preload, cache và quản lý bộ nhớ

FastAPI chạy preload trong lifespan bằng threadpool và chờ hoàn tất trước khi nhận yêu cầu. Thứ tự ưu tiên là `clip_scst` → `transformer` → `attention_lstm` → `lstm`. Server ghi log theo từng runner và tiếp tục khởi động nếu một mô hình gặp lỗi. Cùng cơ chế cache phục vụ cả preload lẫn tải theo nhu cầu. Cache kiểm tra đường dẫn, kích thước và thời điểm sửa checkpoint, yêu cầu thiết bị và định danh vocab/CLIP để quyết định tái sử dụng. [Lifespan của FastAPI](src/image_captioning/demo/app_studio.py) · [Quản lý runner](src/image_captioning/demo/runner_cache.py)

Ước tính ngân sách tải `B` bằng kích thước checkpoint cộng 512 MiB cho CLIP hoặc 100 MiB cho mỗi CNN. Nếu đo được RAM khả dụng, cache yêu cầu ít nhất `1,5 × B + 1.024 MiB`. Với CUDA, VRAM trống cần đạt `B + max(512 MiB, tổng VRAM/8)`. Khi thiếu bộ nhớ để nạp, cache có thể giải phóng runner ưu tiên thấp hơn và thử lại. Chế độ `auto` ưu tiên CUDA và có thể chuyển sang CPU khi nạp. Khi suy luận gặp lỗi bộ nhớ, server thử giải phóng runner ưu tiên thấp hơn rồi chạy lại trên thiết bị của runner đang dùng. Cache được giải phóng khi người dùng gọi API tương ứng hoặc khi server dừng. [Ngưỡng bộ nhớ và eviction](src/image_captioning/demo/runner_cache.py)

Một `RLock` giữ trọn quá trình lấy runner và suy luận, vì vậy yêu cầu so sánh có thể giữ khóa qua cả bốn mô hình. Trường `ms` đo bên trong runner, gồm bước chuẩn hóa tensor ảnh, truyền lên thiết bị, trích đặc trưng và sinh caption. Với CUDA, runner đồng bộ trước và sau phép đo. Chi phí upload, giải mã ảnh từ tệp, chờ khóa và nạp checkpoint nằm ngoài phép đo trên giao diện. Preload giúp giảm thời gian chờ nạp ở yêu cầu đầu tiên nếu runner đã nằm trong cache. [Khóa và thực thi yêu cầu](src/image_captioning/demo/app_studio.py) · [Phép đo của runner](src/image_captioning/demo/social_inference.py)

### 5.3. Biên tập nội dung bằng Gemini

Trình duyệt gửi caption gốc hoặc bản nháp cùng các tùy chọn. Backend dùng `google-genai` gọi `client.interactions.create` với `store=False` và schema JSON yêu cầu `caption`, `hashtags`. Payload gửi đến Gemini gồm văn bản và tùy chọn biên tập. Prompt yêu cầu giữ dữ kiện nguồn và tránh thêm chi tiết ảnh ngoài caption. Backend kiểm tra kiểu dữ liệu, giữ nguyên caption trong chế độ chỉ sinh hashtag, lọc ký tự hashtag, gộp trùng không phân biệt hoa thường và giới hạn theo số lượng yêu cầu.

Studio có chín phong cách, gồm Tự nhiên, Hài hước, Lãng mạn, Gen Z / Bắt trend, Chuyên nghiệp, Ngắn gọn, Kể chuyện, Marketing và Tùy chỉnh. Caption tối đa 5.000 ký tự, mô tả phong cách riêng tối đa 300 ký tự, số hashtag 1–10 (mặc định 5), có tùy chọn emoji. Mã hiện đặt `gemini-3.5-flash-lite` làm giá trị mặc định khi biến `GEMINI_MODEL` vắng mặt. Trạng thái `gemini_ready` chỉ phản ánh sự hiện diện của khóa. Thành công của lời gọi còn phụ thuộc quyền truy cập model đã cấu hình, hạn mức và kết nối. Khóa nhập từ giao diện chỉ nằm trong tiến trình server đến khi dừng, hoặc có thể được cấp qua biến môi trường hay `.env`. Các mô hình PyTorch vẫn phục vụ sinh caption khi chưa cấu hình Gemini. [Tích hợp Gemini](src/image_captioning/demo/social_gpt.py) · [Schema rewrite](src/image_captioning/demo/app_studio.py)

### 5.4. Giao diện và quy trình sử dụng

Giao diện dùng nền `#F8FAFC`, thẻ trắng và màu nhấn `#2563EB`. Vùng xem trước bám theo cuộn ở cột phải trên màn hình rộng. Từ 760 px trở xuống, nội dung chuyển thành một cột và khối xem trước cuộn cùng trang.

1. **Thêm ảnh.** Chọn tệp hoặc kéo thả, xem ảnh và thông tin tệp. Khi đổi hoặc xóa ảnh, Studio đặt lại caption, hashtag và kết quả so sánh của ảnh cũ.
2. **Sinh caption.** Chọn kiến trúc hoặc mở hộp thoại so sánh bốn mô hình. Kết quả hiển thị chú thích, thời gian và chế độ giải mã của từng mô hình, hoặc lỗi tương ứng. Người dùng có thể chuyển một caption sang trình biên tập và xem lại caption gốc.
3. **Cá nhân hóa.** Sửa caption và hashtag, khôi phục caption gốc, viết lại bằng Gemini hoặc chỉ tạo hashtag. Vùng xem trước cập nhật theo nội dung đang nhập. Người dùng có thể sao chép nội dung, tải `social_caption.txt` UTF-8 hoặc thử nút đăng bài mô phỏng. Nút này chỉ cập nhật trạng thái trên trang.

[Giao diện HTML](src/image_captioning/demo/web/index.html) · [CSS Studio](src/image_captioning/demo/web/studio.css) · [Luồng thao tác](src/image_captioning/demo/web/studio.js)

## Chương 6. Hướng dẫn cài đặt, vận hành và hướng phát triển

### 6.1. Môi trường và tài nguyên

Chạy các lệnh từ thư mục gốc. Ví dụ dưới đây dùng PowerShell và môi trường Python 3.11. `requirements.txt` chứa PyTorch, torchvision, Pillow, FastAPI, Uvicorn, `python-multipart`, `python-dotenv`, `google-genai`, SentencePiece, `pycocoevalcap` và các thư viện hỗ trợ.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path .\src).Path
```

Nhánh CLIP/BARTpho cần thêm `transformers`, hiện thiếu trong `requirements.txt`. Khi dùng Transformers 4.57.1 để tải các trọng số gốc dạng `pytorch_model.bin` của CLIP và BARTpho, trình nạp yêu cầu PyTorch từ 2.6. Ngưỡng này xung đột với `torch<2.6` trong manifest hiện tại. Ví dụ cấu hình cho một môi trường riêng chạy đủ bốn mô hình với trọng số upstream dạng `.bin` là cài một cặp PyTorch/torchvision tương thích từ nhánh 2.6/0.21 trở lên sau bước cài ở trên, rồi cài Transformers. Với CUDA, chọn wheel theo driver và thiết bị của máy. Nếu dùng bản trọng số tương đương ở dạng Safetensors, ràng buộc riêng của trình nạp `.bin` được gỡ bỏ, nhưng vẫn cần kiểm tra sự tương thích của phiên bản thư viện. Workspace có bản cache Safetensors của cả hai mô hình. [Manifest hiện tại](requirements.txt) · [Điều kiện nạp của Transformers 4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/utils/import_utils.py#L1532-L1539) · [Tệp upstream CLIP](https://huggingface.co/openai/clip-vit-base-patch16/tree/main) · [Tệp upstream BARTpho](https://huggingface.co/vinai/bartpho-syllable-base/tree/main)

```powershell
python -m pip install --upgrade "torch>=2.6" "torchvision>=0.21" "transformers==4.57.1"
python -c "import torch, torchvision, transformers; print(torch.__version__, torchvision.__version__, transformers.__version__, torch.cuda.is_available())"
```

Dữ liệu và checkpoint được bỏ qua khi commit Git. Với bản clone mới, cần cung cấp checkpoint, vocab ban đầu và các trọng số pretrained tương ứng để phục vụ web. Ba checkpoint CNN kiểm tra SHA-256 của vocab. Lần chạy đầu cần truy cập nguồn trọng số ImageNet V2 và Hugging Face hoặc một cache đã có sẵn. Huấn luyện và đánh giá cần thêm ảnh, JSONL và feature cache tương ứng. [Quy tắc Git ignore](.gitignore) · [Bộ nạp checkpoint](src/image_captioning/demo/social_inference.py)

| ID trong Studio | Checkpoint mặc định |
| --- | --- |
| `lstm` | `checkpoints/lstm/best.pt` |
| `attention_lstm` | `checkpoints/attention_lstm/best.pt` |
| `transformer` | `checkpoints/transformer/best.pt` |
| `clip_scst` | `checkpoints/clip_bartpho/best_scst.pt` |

### 6.2. Chạy server và client

```powershell
python src/image_captioning/demo/app_studio.py
```

Mở `http://127.0.0.1:8502` sau khi Uvicorn báo khởi động xong. Server phục vụ luôn client và tài nguyên tĩnh. CSS đã build có trong repo. Chỉ cần chạy `npm install` rồi `npm run build:css` trong `src/image_captioning/demo/web` khi cần tạo lại `tailwind.css`. Có thể kiểm tra cấu hình trả về bằng `Invoke-RestMethod http://127.0.0.1:8502/api/config`. Log khởi động cho biết runner nào thực sự được nạp. [Điểm chạy Studio](src/image_captioning/demo/app_studio.py) · [Cấu hình build CSS](src/image_captioning/demo/web/package.json)

Để dùng tính năng viết lại, nhập Gemini API key trong **Cấu hình** hoặc đặt khóa và model ID trong `.env` ở thư mục gốc:

```dotenv
GEMINI_API_KEY=<api_key>
GEMINI_MODEL=<model_id_duoc_cap_quyen>
```

Luồng kiểm tra thủ công gồm tải một ảnh hợp lệ, sinh một caption, so sánh bốn mô hình, chọn một kết quả, thử khôi phục caption sau khi sửa và tải tệp văn bản. Khi cấu hình Gemini, dùng một caption có sẵn để kiểm tra cả viết lại và chỉ sinh hashtag. Nếu gặp lỗi tài nguyên, xem log preload, kiểm tra đường dẫn và chọn lại thiết bị trong Cấu hình.

### 6.3. Tái lập quy trình nghiên cứu

Khi chuẩn bị từ đầu, đặt hai JSON annotation và hai ZIP ảnh KTVIC trong `data/raw/` hoặc để script thử tải các tệp nguồn còn thiếu. Dùng `--verify-only` khi đã có nguồn lẫn đầu ra và muốn kiểm tra lại. Workspace hiện có ảnh giải nén, JSON nguồn, JSONL và vocab. Hai ZIP nguồn cần được cung cấp lại để kiểm toán từ đầu.

```powershell
python scripts/prepare_data.py --download-missing
python scripts/extract_features.py --jsonl data/processed/train.jsonl
python scripts/extract_features.py --jsonl data/processed/val.jsonl
python scripts/extract_clip_feature.py --root . --splits train val test
```

CLI huấn luyện chung hỗ trợ `lstm`, `attention_lstm` và `transformer`. Khi thư mục đầu ra còn trống, chạy `python scripts/train_model.py --model lstm --device auto` để huấn luyện LSTM và thay `--model` cho hai kiến trúc CNN còn lại. CLI mặc định yêu cầu CUDA nếu bỏ qua `--device`. Có thể đổi `training.checkpoint_root` qua `--config` để lưu checkpoint vào thư mục khác. Vì lịch sử vẫn dùng đường dẫn cố định `results/training_curves/<model>_history.json`, hãy dùng workspace riêng nếu đã có lịch sử cho cùng mô hình. Dùng `--resume` để tiếp tục từ checkpoint phù hợp. Lệnh smoke test dưới đây chạy một batch train và một batch validation, không lưu checkpoint. Lệnh đánh giá dùng prefix mới để giữ nguyên kết quả đã lưu.

```powershell
python scripts/train_model.py --model lstm --smoke-test --device auto
python scripts/evaluate_models.py --model attention_lstm --split val --checkpoint checkpoints/attention_lstm/best.pt --output-prefix attention_lstm_val_repeat
```

Để chấm CNN trên test, dùng `--split test --allow-test` với checkpoint đã chọn trên validation và đặt prefix riêng cho từng lần chạy. Khi cần biểu đồ loss của lượt train mới, dùng `python scripts/plot_loss.py --history results/training_curves/lstm_history.json`. Với nhánh CLIP, script SCST nhận checkpoint trước tinh chỉnh làm đầu vào. Chạy đánh giá trên test với checkpoint SCST đã được chọn theo validation.

```powershell
python -m image_captioning.training.train_clip_bartpho --ckpt checkpoints/clip_bartpho/best.pt --out checkpoints/clip_bartpho/scst_repeat.pt
python -m image_captioning.evaluation.eval_clip_bartpho --ckpt checkpoints/clip_bartpho/best_scst.pt --split test --num_beams 4 --tag clip_bartpho_scst_repeat
```

Lệnh SCST chỉ tạo file đầu ra khi CIDEr validation vượt mốc của checkpoint đầu vào. Lệnh đánh giá CLIP dùng tag để tạo tên tệp và sẽ ghi đè nếu trùng tên. Hai demo Gradio trong `app_transformer.py` và `demo/app.py` là điểm chạy riêng. Studio dùng FastAPI và tài nguyên web như trên. [Chuẩn bị KTVIC](scripts/prepare_data.py) · [Huấn luyện CNN](scripts/train_model.py) · [Đánh giá CNN](scripts/evaluate_models.py) · [Tinh chỉnh SCST](src/image_captioning/training/train_clip_bartpho.py) · [Đánh giá CLIP](src/image_captioning/evaluation/eval_clip_bartpho.py)

### 6.4. Hạn chế và hướng phát triển

| Hạn chế hiện tại | Hướng phát triển |
| --- | --- |
| Bốn kiến trúc chưa có kết quả chung trên cùng split, chuẩn hóa và chế độ sinh. Điểm BLEU/CIDEr cũng có thể bỏ qua lỗi đếm hoặc nhận diện sai đối tượng. | Chọn checkpoint trên validation theo quy tắc CIDEr rồi BLEU-4, đánh giá một lượt trên test với chính sách chuẩn hóa chung, công bố greedy và beam thành các cấu hình có ghi rõ. Bổ sung đánh giá thủ công về độ đúng của đối tượng, số lượng và hành động. |
| Timing hiện thiếu benchmark CLIP và thiếu thông tin máy, warm-up hay tải đồng thời. Khóa tiến trình làm các yêu cầu suy luận chờ nhau. | Đo theo cùng máy với batch 1 và theo batch, lưu thiết bị, phiên bản thư viện, p50/p95 và tách độ trễ khi cache nguội/ấm. Dựa trên phép đo bộ nhớ để cân nhắc hàng đợi hoặc worker riêng, và dùng lại đặc trưng ảnh của ba CNN trong luồng so sánh. |
| Manifest thiếu Transformers và giới hạn Torch cần cập nhật cho trọng số upstream. Metadata CLIP thiếu hash đầu vào và cấu hình SCST thực chạy. | Khóa bộ phiên bản tương thích, lưu hash checkpoint/dữ liệu, tham số chạy, reward và epoch được chọn. Bổ sung luồng huấn luyện có giám sát CLIP + BARTpho để tái lập từ đầu. |
| Vocabulary theo âm tiết dễ kiểm toán nhưng bỏ qua ranh giới từ đa âm tiết. KTVIC chỉ đại diện cho các miền ảnh đã có trong tập. | So sánh có kiểm soát với tokenizer subword hoặc phân đoạn từ, kiểm tra chất lượng trên ảnh ngoài tập và nhóm lỗi caption theo nội dung ảnh. |
| Studio là demo cục bộ. Cấu hình đường dẫn checkpoint, đặt khóa Gemini và xóa cache có hiệu lực trong tiến trình dùng chung. | Nếu triển khai nhiều người dùng, bổ sung xác thực và giới hạn tần suất, cấp khóa Gemini phía máy chủ và thay trường đường dẫn tự do bằng danh mục checkpoint do quản trị viên quản lý. |

Trong đợt rà soát, số liệu được đối chiếu với tệp kết quả, hash của nhóm CNN được kiểm tra và ba checkpoint CNN được nạp thành công. Cả ba decoder chạy được trên đặc trưng cache và cả ba runner của Studio sinh được caption trên CPU từ một ảnh KTVIC. Lệnh smoke test huấn luyện LSTM ở mục 6.3 cũng chạy thành công trên CPU. Điểm BLEU/CIDEr là kết quả thực nghiệm đã lưu. Phiên rà soát chưa chạy lại toàn bộ lượt chấm, chưa kiểm thử Studio qua HTTP và chưa kiểm chứng giao dịch Gemini trực tiếp.

### Kết luận

Dự án đã hiện thực hóa toàn bộ luồng từ kiểm toán KTVIC, tiền xử lý, huấn luyện và suy luận đến biên tập chú thích trên web. Trên validation, Attention LSTM đạt CIDEr tốt nhất trong nhóm CNN, còn LSTM có thời gian suy luận thấp nhất trong lượt đo đã ghi. Trên test, SCST cải thiện BLEU và CIDEr so với checkpoint CLIP + BARTpho trước tinh chỉnh. Một lượt chấm chung và một benchmark suy luận trên cùng phần cứng sẽ cung cấp căn cứ để chọn kiến trúc mặc định theo cả chất lượng lẫn độ trễ.
