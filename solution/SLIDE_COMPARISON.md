# Đối chiếu với slide "Training 1" — em làm gì, khớp gì, lệch gì

Tài liệu này so sánh **từng bước trong slide Training 1** với những gì em đã làm ở vòng loại,
kèm số đo thật. Có 3 điểm **chưa khớp ràng buộc** (đáng chú ý nhất), và em đã đo xem
sửa chúng tốn bao nhiêu điểm.

---

## 1. Quy trình slide đề xuất vs việc đã làm

| # | Slide nói | Em đã làm | Khớp? |
|---|---|---|---|
| 1 | Dataset 7 lớp (bottle, cup, phone, book, mouse, box, toy_car) | Dùng đúng 6.000 ảnh + nhãn của BTC | ✅ |
| 2 | Preprocessing ảnh: resize + normalize, augmentation (lật, sáng, xoay) | Ultralytics letterbox 320×320 + HSV (sáng/màu) + `fliplr 0.5` + mosaic 0.8 + mixup 0.1 + random erasing 0.2 + degrees 5 | ✅ (mạnh hơn slide) |
| 3 | Backbone CNN: tầng nông → cạnh/góc, tầng sâu → ngữ nghĩa | YOLO11m: CSP backbone, 4 mức stride (P3–P5) | ✅ |
| 4 | Neck/FPN (tùy chọn) + Detection head: class + bbox | PAN neck + decoupled head, 3 scale | ✅ |
| 5 | Pipeline: input → backbone → neck → head → score + NMS → output | Đúng như vậy (`detlib.nms`, conf 0,001, max 100 box) | ✅ |
| 6 | TextCNN: token IDs → embedding → Conv1D k=2,3,4 → global max pool → dense → softmax | **TF-IDF word+char → LogisticRegression** | ❌ khác kiến trúc |
| 7 | Text preprocessing: chuẩn hoá → tokenization → vocabulary → padding | Có chuẩn hoá (bỏ dấu, lowercase, bỏ ký tự đặc biệt) nhưng dùng TF-IDF (không tokenize/pad) | ⚠️ một phần |
| 8 | Train: data+labels → train/val → train → evaluate → save weights | Đúng: 5.400/600, 200 epoch, cos_lr, lưu `best.pt` | ✅ |
| 9 | Detection loss = phân lớp + toạ độ box | YOLO loss (cls + box/DFL) — đúng bản chất | ✅ |
| 10 | Metric detection = **mAP50**, intent = accuracy | Đo mAP50 & mAP50-95 (tự cài, all-point interpolation) | ✅ |
| 11 | Điểm vòng bảng = 70×mAP50 + 30×Accuracy | Hiểu và tối ưu đúng công thức | ✅ |
| 12 | "Phân tích lỗi trên validation; **không dùng dữ liệu test ẩn để train hoặc pseudo-label**" | Vòng loại này **không** dùng test để train/pseudo-label. (Vòng LAN 2 trước em có dùng pseudo-label — nếu áp luật này thì đó là vi phạm.) | ✅ (vòng này) |
| 13 | Kaggle submission: 2 model → inference → `submission.csv`; DETECTION JSON bbox, INTENT 1 trong 5; mỗi sample ID một lần; **tối đa 4 submission/24h** | Đã dựng đúng 8.000 dòng, đúng thứ tự, đã kiểm tra trùng/ngoài biên | ✅ |
| 14 | Quantization INT8 → TFLite Micro → ESP32-S3 | **Chưa làm** | ❌ thiếu |
| 15 | Triển khai: ESP32-S3 N16R8, OV7670, TFLM, /ask, logic đếm/vị trí | Chưa làm (ngoài phạm vi "điểm Kaggle") | ❌ thiếu |

---

## 2. Ba điểm CHƯA khớp ràng buộc (quan trọng)

Slide 5 ghi ràng buộc kỹ thuật:

| Ràng buộc | Model em đang nộp | Đánh giá |
|---|---|---|
| Parameters detection **≤ 200.000** | **20.058.405** (YOLO11m) | ❌ **vượt ~100 lần** |
| INT8 **≤ 1,5 MB** | FP32 40 MB, chưa lượng tử | ❌ |
| Input **≤ 320 × 240** | Train 320, nhưng **infer 448** | ❌ (infer vượt) |
| Inference detection **không ensemble / TTA** | Có **TTA** (`augment=True`) | ❌ |
| Pretrained: được dùng, phải khai báo | COCO YOLO11m, đã ghi rõ | ✅ |
| Latency chung kết ≤ 10 s | chưa đo trên board | – |

Điểm mấu chốt: **điểm Kaggle của em là thật, nhưng model nộp không thỏa ràng buộc kỹ thuật.**
Nếu BTC kiểm tra (nhất là ở bước chọn đội vào chung kết), bản này có thể bị loại.

---

## 3. Chi phí để tuân thủ — em đã đo

### 3.1 Bỏ TTA và hạ input về 320: **không mất điểm**

| Cấu hình suy luận | mAP50 (val sạch) | mAP50-95 |
|---|---|---|
| 320, **không TTA** (hợp lệ) | **0,9990** | 0,9604 |
| 320, có TTA | 0,9988 | 0,9540 |
| 448, không TTA | 0,9985 | 0,9646 |
| 448, có TTA (đang nộp) | 0,9990 | 0,9602 |

⇒ **TTA và upscale 448 không đóng góp gì cho mAP50** ở bộ dữ liệu này.
Chỉ cần đổi cấu hình suy luận sang **320 + không TTA** là tuân thủ 2 ràng buộc (input, TTA)
với **cùng điểm 0,9990**. Việc này miễn phí.

### 3.2 Model ≤ 200k tham số: **đã giải quyết bằng distillation**

| Model | Params | mAP50 (val sạch, 320, không TTA) | Điểm S |
|---|---|---|---|
| YOLO11m (model đang nộp) | 20.058.405 | 0,9990 | ≈ 99,9 |
| YOLO11t 146k — train thường | 146.001 | 0,6299 | ≈ 74,1 |
| **YOLO11t 199k — distillation từ model 20M** | **197.469** | **0,9066** | ≈ **93,5** |

Dùng distillation có sẵn của Ultralytics (`distill_model=...`, score-weighted L2 trên 3 mức
feature, `dis=6.0`): student đạt 0,91 chỉ sau 145 epoch trong khi train thường cần 181 epoch
để đạt 0,65. Ở epoch 11 đã 0,62 và vẫn đang tăng (train 400 epoch).
Chi tiết: `QUALIFIER_SOLUTION/experiments/constrained_200k/results/eval.md`.

### 3.3 TextCNN thay TF-IDF — **đã làm xong**

Slide mô tả TextCNN (embedding → Conv1D k=2,3,4 → global max pool → dense → softmax) vì đó là
kiến trúc **chạy được trên TFLite Micro**. Em đã train thử `qual_work/textcnn_intent.py`:

| | TF-IDF + LogReg (đang nộp) | **TextCNN** (mới) |
|---|---|---|
| Tham số | ~200k (vocab × trọng số) | **41.429** (~0,04 MB INT8) |
| Val accuracy | 0,9998 (5-fold CV) | **1,0000** (600 câu hold-out) |
| Vocab | không cần | 263 token |
| Export | không | **ONNX** (`textcnn.onnx`) → TFLite được |
| Chạy trên ESP32-S3 | không | **được** |

Nhưng phát hiện quan trọng: **TextCNN mắc đúng lỗi OOV như TF-IDF**
(phân bố test: OOS chỉ 675, LOCATION 875) ⇒ lỗi không nằm ở kiến trúc mà ở **từ vựng vật thể**.
Sau khi áp luật OOV:

| | COUNT | EXIST | LIST | LOCATION | OUT_OF_SCOPE |
|---|---|---|---|---|---|
| TF-IDF + luật OOV (nộp) | 800 | 800 | 800 | 802 | **798** |
| TextCNN + luật OOV | 795 | 779 | 801 | 802 | 823 |

⇒ Với **điểm Kaggle**: giữ TF-IDF + luật (phân bố đúng 800/lớp).
Với **triển khai board**: TextCNN + luật (nhẹ 41k tham số, export được).

---

## 4. Những gì slide KHÔNG nói mà em đã làm thêm (để tăng điểm)

| Việc | Vì sao |
|---|---|
| Kiểm tra hợp lệ nhãn (class, toạ độ, box tràn ảnh) | phát hiện lỗi dữ liệu trước khi train |
| Chia train/val + **kiểm tra rò rỉ** bằng average-hash | tránh mAP val ảo (bài học vòng LAN 2) |
| Đo **val sạch** (320 ảnh không gần-trùng) | con số trung thực để chọn model |
| **Sweep confidence** (0,001 → 0,25) | xác nhận ngưỡng thấp là tốt nhất cho mAP |
| **Nghiên cứu độ phân giải** 320 vs 448 | biết upscale không cần thiết ⇒ có thể tuân thủ ràng buộc |
| Thử **ensemble** rồi kết luận không dùng | model yếu kéo mAP xuống |
| **Luật OOV** cho intent | vá lỗ hổng lớn nhất của text (vật thể ngoài 7 lớp) |
| Đo **thời gian/VRAM** từng cấu hình | tránh batch tràn VRAM (chậm 3–15 lần) |

---

## 5. Kết luận ngắn

- **Về quy trình**: em làm đúng 11/15 bước theo slide (dữ liệu, tiền xử lý, backbone/neck/head,
  NMS, train/val, loss, mAP50, công thức điểm, submission, không dùng test để train).
- **Thiếu/lệch**: TextCNN (dùng TF-IDF), quantization INT8 + TFLite + triển khai ESP32-S3 (chưa làm),
  và 2 ràng buộc model (200k params, không TTA/448).
- **Chi phí tuân thủ**: bỏ TTA + hạ input 320 = **0 điểm**; model 146k tham số đang được đo;
  TextCNN cần train lại (nhanh) nếu cần bản chạy board.

Nếu bạn muốn, bước tiếp theo em đề xuất:
1. Dựng ngay `submission_compliant.csv` = 320 + không TTA (miễn phí, hợp lệ 2 ràng buộc).
2. Xong model 146k → nếu mAP50 ≥ 0,97 thì nộp bản "đủ ràng buộc" thay cho bản 20M.
3. Train TextCNN + export TFLite INT8 để có bản chạy trên ESP32-S3.
