# PIPELINE — mọi việc đã làm để tạo ra model vòng loại

Tài liệu này ghi lại **toàn bộ quy trình**, kèm số đo thật và lý do của từng quyết định.
Thứ tự đọc = thứ tự làm.

---

## BƯỚC 0. Dữ liệu BTC cung cấp

| Mục | Giá trị |
|---|---|
| Ảnh train | 6.000 ảnh PNG **320×240** |
| Ảnh test | 4.000 ảnh (cùng kích thước) |
| Lớp | 7: `bottle, cup, phone, book, mouse, box, toy_car` |
| Nhãn | 6.000 file `.txt` **đã có sẵn** (YOLO chuẩn hoá) |
| Intent | `intent_train.csv` 6.000 câu (1.200/lớp) · `intent_test.csv` 4.000 câu |
| Submission | `sample_submission.csv` 8.000 dòng (4.000 DETECTION + 4.000 INTENT) |

**Về việc "dán nhãn":** bộ này **không cần gán nhãn tay** — BTC đã gán sẵn box cho cả 6.000 ảnh.
Phần "label" em làm là: **kiểm tra tính hợp lệ của nhãn**, chuyển đổi toạ độ để chấm điểm,
và với phần text là **xây bộ từ điển + luật gán nhãn OOV** (mục 6). Nếu bạn muốn tự gán nhãn
cho ảnh mới thì dùng Label Studio/CVAT và export YOLO — cùng định dạng với bộ này.

### Định dạng nhãn (YOLO)

```
<class_id> <cx> <cy> <w> <h>      # tất cả chuẩn hoá [0,1], gốc trên-trái
0 0.559375 0.295833 0.093750 0.116667
```

Đổi sang pixel để chấm điểm / xuất submission:

```python
x1 = (cx - w/2) * 320 ;  y1 = (cy - h/2) * 240
x2 = (cx + w/2) * 320 ;  y2 = (cy + h/2) * 240
```

---

## BƯỚC 1. `01_build_dataset.py` — kiểm tra nhãn + chia dữ liệu

Script làm 3 việc:

**1.1 Kiểm tra nhãn** (không sửa, chỉ phát hiện lỗi):

| Kiểm tra | Kết quả trên 6.000 ảnh |
|---|---|
| `class_id` ngoài 0..6 | 0 |
| toạ độ ngoài [0,1] hoặc w/h ≤ 0 | 0 |
| box tràn ra ngoài ảnh (sau khi ×320×240) | 0 |
| file nhãn rỗng (ảnh không có vật thể) | 0 |

Nhãn sạch hoàn toàn ⇒ không phải lọc bỏ gì.

**1.2 Thống kê** (dùng để chọn cấu hình train):

| Lớp | Số box | w×h trung vị (px) | Ghi chú |
|---|---|---|---|
| bottle | 5.798 | 30 × 47 | |
| cup | 5.707 | 34 × 35 | |
| phone | 5.728 | 38 × 32 | |
| book | 5.199 | 65 × 51 | to |
| mouse | 5.510 | 28 × 22 | **nhỏ nhất** |
| box | 5.121 | 64 × 67 | to |
| toy_car | 5.711 | 25 × 23 | **nhỏ** |
| **tổng** | **38.774** | – | 6,46 box/ảnh, max 12 |

- Diện tích box: p10 = 405 px², p50 = 1.254 px², p90 = 4.557 px².
- **40,4% số box nhỏ hơn 32×32** → đây là lý do **suy luận ở 448** thay vì 320 (mục 5).

**1.3 Chia train/val**: random `seed=0`, **5.400 train / 600 val**, tạo
`dataset/{images,labels}/{train,val}` bằng **hardlink** (không tốn dung lượng) +
`dataset/data.yaml`. Danh sách file ghi ở `data/splits/{train,val}.txt`.

---

## BƯỚC 2. `02_check_leak.py` — kiểm tra rò rỉ train/val

Ảnh là render tổng hợp, nhiều ảnh cùng cảnh chỉ khác góc rất nhỏ ⇒ val có thể "nhìn thấy"
ảnh tương tự trong train, làm mAP val bị ảo (bài học từ vòng trước).

Cách đo: **average-hash 8×8** (resize 8×8 grayscale, nhị phân hoá theo trung bình),
khoảng cách Hamming giữa mỗi ảnh val và ảnh train gần nhất.

| Chỉ số | Kết quả |
|---|---|
| Hamming val→train: p10/p50/p90 | 3 / 7 / 11 |
| Số ảnh val có gần-trùng (≤6) | **280/600** |
| **Số ảnh val sạch (không gần-trùng)** | **320/600** |

Kết luận quan trọng: đo mAP trên cả hai tập cho kết quả gần như nhau
(0,9813 vs 0,9808) ⇒ ở bộ dữ liệu này **rò rỉ không đáng kể** (khác vòng trước, nơi
val bị lạc quan ~0,1). Từ đây em báo cáo **val sạch** cho chắc chắn.

---

## BƯỚC 3. `03_train_det.py` — train detector

### 3.1 Chọn model và cấu hình

```powershell
& $py scripts\03_train_det.py --model yolo11m.pt --data dataset/data.yaml `
      --imgsz 320 --epochs 200 --batch 24 --workers 12 `
      --scale 0.7 --mosaic 0.8 --mixup 0.1 --erasing 0.2 --close_mosaic 25 --degrees 5 `
      --name q_m320 --seed 2
```

| Tham số | Giá trị | Lý do |
|---|---|---|
| Model | **YOLO11m** (20.058.405 params, 68,3 GFLOPs) | cân bằng độ chính xác/tốc độ; dữ liệu 5.400 ảnh đủ để model vừa học tốt |
| Pretrained | COCO, **remap 4/7 lớp** theo tên | bottle/cup/book/mouse... trùng tên COCO ⇒ tận dụng đặc trưng sẵn có |
| `imgsz` | **320** | đúng độ phân giải gốc, không méo vật thể |
| `batch` | **24** | VRAM ~4 GB (còn dư), throughput tốt; batch lớn hơn không nhanh hơn |
| `workers` | 12 | 16 luồng CPU dùng cho mosaic/augmentation |
| `epochs` | 200, `cos_lr` | đủ hội tụ, LR giảm dần theo cosine |
| optimizer | **auto → MuSGD(lr=0.01, momentum=0.9)** | Ultralytics tự chọn theo dữ liệu |
| augmentation | scale 0.7, mosaic 0.8, mixup 0.1, erasing 0.2, degrees 5, fliplr 0.5, HSV mặc định | tăng đa dạng, chống học vẹt bối cảnh |
| `close_mosaic 25` | tắt mosaic ở 25 epoch cuối | giúp hội tụ ở ảnh "sạch" như lúc test |
| `val_conf 0.01`, `max_det 100` | riêng cho validation | giảm số ứng viên NMS, validation nhanh mà mAP gần như không đổi |

### 3.2 Tối ưu cho GPU Intel Arc (XPU)

1. **Batch phải vừa VRAM.** Đo thực tế trên Arc B580 12,5 GB:
   - `yolo11s @320 batch 32` → 2,45 GB, 17–21 s/epoch
   - `yolo11m @320 batch 24` → ~4 GB, **33,5 s/epoch** (200 epoch = 1,887 giờ)
   - `yolo11m @448 batch 8` → 2,08 GB nhưng **~120 s/epoch** (5.400 ảnh/8 = 675 iter)
   - Kinh nghiệm vòng trước: batch 8 @1280 tràn 11,9/12,5 GB → chậm gấp 15 lần.
     **Luôn theo dõi cột `GPU_mem` trong log**; nếu sát 12 GB thì giảm batch.
2. **NMS trên XPU rất chậm** → `lib/xpu_patch.py` chuyển NMS sang CPU
   (từ ~1,3 s/ảnh xuống ~15 ms/ảnh). Patch này được import tự động trong `lib/detlib.py`
   và trong script train, nên validation nhanh hơn nhiều mà kết quả không đổi.
3. **Không chạy 2 job train song song** nếu tổng VRAM > 12 GB (sẽ thrash).

### 3.3 Kết quả train (log: `logs/q_m320_results.csv`)

| Chỉ số (val 600 ảnh, conf 0.01) | Giá trị |
|---|---|
| Precision / Recall | 0,995 / 0,993 |
| **mAP50 / mAP50-95** | **0,995 / 0,956** |
| Thời gian | 1,887 giờ |
| Tốc độ suy luận | 7,2 ms/ảnh (320) |

---

## BƯỚC 4–5. Đánh giá và chọn cấu hình suy luận

### 4.1 Đánh giá (`04_eval_q.py`)

Tự cài đặt mAP (không phụ thuộc pycocotools): với từng lớp, sắp xếp detection theo score,
khớp GT theo IoU, tính AP bằng **nội suy all-point**, rồi lấy trung bình 7 lớp;
mAP50-95 = trung bình tại 10 ngưỡng IoU 0,5→0,95.

```powershell
& $py scripts\04_eval_q.py --models models\q_m320_best.pt --imgsz 448 --tta 1 --clean 1
# val: 320 images, 2263 boxes (clean subset)
#   mAP50=0.9990   mAP50-95=0.9602
```

### 4.2 Nghiên cứu độ phân giải suy luận

| Model | infer | clean val mAP50 | mAP50-95 |
|---|---|---|---|
| s@320 (17 epoch) | 320 + TTA | 0,9808 | 0,862 |
| s@320 | **448 + TTA** | **0,9832** | **0,875** |
| m@320 (200 epoch) | 320 + TTA | 0,9988 | 0,954 |
| **m@320 (nộp)** | **448 + TTA** | **0,9990** | **0,960** |

⇒ **Upscale lên 448 khi suy luận** giúp vật nhỏ (mouse, toy_car) rõ hơn: +0,002 mAP50 nhưng
**+0,012 mAP50-95** (biên box chuẩn hơn hẳn).

### 4.3 Sweep confidence (`05_sweep_q.py`)

| conf | số box (320 ảnh) | mAP50 | mAP50-95 |
|---|---|---|---|
| **0,001** | 4.580 | **0,9990** | 0,9602 |
| 0,01 | 4.208 | 0,9990 | 0,9601 |
| 0,10 | 4.056 | 0,9990 | 0,9596 |
| 0,25 | 4.019 | 0,9985 | 0,9592 |

⇒ Với mAP, **conf càng thấp càng tốt** (nhiều recall hơn, FP ở cuối bảng xếp hạng không
ảnh hưởng). Chọn `conf = 0,001`, `max_det = 100`.

### 4.4 Thử ensemble — và kết luận KHÔNG dùng

| Cấu hình | mAP50 |
|---|---|
| m@320 một mình | **0,9990** |
| (s@320 + m@320) union-NMS | 0,9961 |

Model yếu hơn kéo mAP xuống ⇒ **nộp model mạnh nhất**, không ghép. (Đây là lần thứ hai
trong cuộc thi em đo được "ensemble không phải lúc nào cũng tốt".)

---

## BƯỚC 6. `08_build_sub.py` — dựng submission

1. Chạy model trên 4.000 ảnh test với **TTA** (`augment=True`) ở `imgsz 448`.
2. (Nếu nhiều model) hợp nhất bằng **union + NMS class-wise IoU 0,55**; ở đây chỉ 1 model.
3. Giữ `conf ≥ 0,001`, tối đa **100 box/ảnh**, sắp xếp score giảm dần.
4. **Kẹp toạ độ** vào `[0,320]×[0,240]` (TTA có thể vượt biên), bỏ box suy biến.
5. Ghi JSON compact: `{"class_id":5,"score":0.97573,"bbox":[56.6,72.81,106.42,117.1]}`
   — **bbox pixel `[x_min, y_min, x_max, y_max]`** đúng yêu cầu đề.
6. Dòng INTENT lấy từ `results/intent_test_predictions.csv`.
7. **Giữ đúng thứ tự `sample_id`** của `sample_submission.csv`.

Kết quả: 8.000 dòng, **29.579 box** (7,4/ảnh; 25.980 box có score ≥ 0,5), không box nào
ngoài biên, không ảnh rỗng. Chạy lại script cho file **giống hệt từng byte** (đã kiểm).

---

## BƯỚC 7. Intent — xem `INTENT.md`

Tóm tắt: TF-IDF word+char → LogisticRegression (**CV 0,9998**) + **luật OOV** cho câu hỏi về
vật thể ngoài 7 lớp (sửa đúng 74/74 câu trên test, đưa phân bố về 800/lớp).

---

## Sai sót đã gặp và cách sửa (để lần sau tránh)

| Lỗi | Hậu quả | Cách sửa |
|---|---|---|
| `--resume` mà thiếu `--data` | nạp nhầm dataset 10 lớp cũ → `size mismatch [7] vs [10]` | luôn truyền `--data` + cùng `--imgsz/--batch` khi resume |
| Kill tiến trình bằng `wmic ... grep q_m448` | khớp cả **parent pid** của job khác → giết nhầm lần train tốt | kill theo **job id** của công cụ chạy nền, không kill theo chuỗi lệnh |
| Train m@448 (160 epoch) | ~120 s/epoch → 5 giờ, không kịp | train ở 320 (34 s/epoch) rồi **suy luận 448** — cùng lợi ích, rẻ hơn 10× |
| Ghép s@320 (17 epoch) vào ensemble | mAP giảm 0,9990 → 0,9961 | chỉ ensemble các model tương đương chất lượng |
| `val_clean.txt` ghi stem thay vì tên file | lọc ra 0 ảnh → mAP = 0 | thống nhất khoá là **tên file có `.png`** |
| Chạy 2 job train song song | VRAM vượt 12,5 GB → chậm 3–15× | train tuần tự, hoặc tổng VRAM ≤ 10 GB |

---

## Bảng tham số cuối cùng (dùng để nộp)

```yaml
detector:
  weights: models/q_m320_best.pt        # YOLO11m, 20,06M params
  train:   imgsz 320, batch 24, epochs 200, cos_lr, MuSGD lr 0.01
  infer:   imgsz 448, tta true, conf 0.001, max_det 100, nms_iou 0.7
  output:  bbox pixel [x_min,y_min,x_max,y_max], clamps 320x240
intent:
  model:   TF-IDF (word 1-2 + char_wb 2-5) + LogisticRegression C=20
  extra:   luật OOV (từ điển 7 lớp + đồng nghĩa) -> OUT_OF_SCOPE
  cv:      0.9998 (5-fold, 6000 câu)
```
