# solution/ — lời giải vòng loại (bản đóng gói)

Thư mục này chứa code + dữ liệu chia sẵn để **tái lập bản nộp** vòng loại
Edge AI Challenge 2026. Đây là phần "chạy được" của package `FINAL_VONG_LOAI/`;
xem `../README.md` để có tổng kết toàn bộ quá trình và `../analysis/` cho các
script phân tích/thí nghiệm.

```
solution/
├─ README.md                  ← bạn đang đọc
├─ PIPELINE.md                ← chi tiết từng bước: nhãn → chia data → train → đánh giá → nộp
├─ INTENT.md                  ← phân tích text: mô hình, luật OOV, thí nghiệm
├─ SETUP.md                   ← cài môi trường (PyTorch XPU + Ultralytics)
├─ SLIDE_COMPARISON.md        ← đối chiếu bài làm với slide hướng dẫn của BTC
├─ scripts/
│  ├─ 00_fix_dataset_path.py  ← sửa `path:` trong data.yaml sau khi copy package
│  ├─ 01_build_dataset.py     ← kiểm tra nhãn + chia train/val + data.yaml + thống kê
│  ├─ 02_check_leak.py        ← đo rò rỉ train/val (average-hash) → val_clean.txt
│  ├─ 03_train_det.py         ← train YOLO11 (XPU, batch/VRAM-aware, có --distill)
│  ├─ 04_eval_q.py            ← mAP50 / mAP50-95 trên val và val sạch + per-class
│  ├─ 05_sweep_q.py           ← sweep ngưỡng confidence / NMS IoU
│  ├─ 06_intent_q.py          ← CV 5 mô hình intent
│  ├─ 07_intent_oov.py        ← intent + luật OOV → file dự đoán
│  ├─ 08_build_sub.py         ← dựng submission kiểu cũ (TTA, 448) — không dùng cho bản cuối
│  └─ 09_build_sub_final.py   ← **dựng đúng bản nộp** (320×240, no-TTA, conf 0,0005, IoU 0,65)
├─ lib/
│  ├─ detlib.py               ← predict_dir / NMS / WBF / to_submission
│  └─ xpu_patch.py            ← patch NMS XPU → CPU (nhanh gấp 2,5 lần khi train)
├─ dataset/                   ← 5.400 train / 600 val, hardlink tới dữ liệu gốc (506 MB)
│  └─ data.yaml               ← path đã trỏ đúng vào package
├─ data/                      ← splits/, val_clean.txt (320 ảnh)
├─ configs/classes.txt
└─ models -> ../models        ← junction tới model trong package
```

`dataset/` được tạo bằng hardlink nên không tốn thêm dung lượng đĩa. Nếu copy
package sang máy khác, hardlink sẽ thành bản copy thật (đĩa cần thêm ~506 MB).

## Model dùng để nộp

| File | Params | Ghi chú |
|---|---|---|
| `models/soup_kd3_c_FINAL.pt` | 199.253 | **bản nộp** — soup 50/50 của q_kd2 best + q_kd3 last |
| `models/q_kd3_last.pt` | 199.253 | thành phần soup (val sạch 0,9286) |
| `models/q_kd2_best.pt` | 199.253 | thành phần soup (0,9274) |
| `models/q_kd1_best.pt` | 199.253 | bản đã nộp đạt LB 92,95 (0,9163) |
| `models/q_tiny_best.pt` | 146.001 | đối chứng train thường (0,6374) |
| `models/teacher_q_m320_best.pt` | 20.058.405 | giáo viên distillation (không nộp) |
| `models/textcnn_intent.pt` | 41.429 | intent, val accuracy 1,0000 |

## Kết quả

> Bản nộp **cuối cùng** dùng model 199k tham số (ràng buộc slide 5), không dùng
> YOLO11m 20M dưới đây. Xem `../README.md` (mục 1 và 6) để có bảng điểm đầy đủ.

| Hạng mục | Kết quả |
|---|---|
| **Detection BẢN NỘP** (`../models/soup_kd3_c_FINAL.pt`, 199.253 params, 320×240, không TTA) | **mAP50 = 0,9325** · mAP50-95 = 0,7423 |
| Detection giáo viên YOLO11m 20M (không hợp lệ, chỉ tham chiếu) | 0,9990 · 0,9604 |
| Intent (5-fold CV) | **0,9998** |
| Intent TextCNN | accuracy 1,0000 (41.429 params) |
| Intent trên test | luật OOV sửa 148 câu → phân bố 800/800/800/798/802 |
| Điểm S ước tính (bản 199k) | **≈ 94,8** (bản 20M ≈ 99,8 nhưng vượt ràng buộc) |

## Chạy lại

Package đã đóng gói sẵn: chạy từ `FINAL_VONG_LOAI/`, script tự suy ra đường dẫn.

```bash
cd FINAL_VONG_LOAI
python solution/scripts/04_eval_q.py --models models/soup_kd3_c_FINAL.pt --imgsz 320 --tta 0 --clean 1
python solution/scripts/09_build_sub_final.py --weights models/soup_kd3_c_FINAL.pt \
       --out submission/submission_rebuild.csv
```

Đã kiểm chứng: `09_build_sub_final.py` cho ra file **giống hệt từng byte** với
`submission/submission_FINAL.csv`.

Muốn train lại từ đầu: `01_build_dataset.py` → `02_check_leak.py` →
`03_train_det.py` (giáo viên YOLO11m @320) → distillation (`--distill <teacher.pt>`
`--dis 6.0`, xem `logs/q_kd*.log` cho đúng tham số) → `06_intent_q.py` →
`07_intent_oov.py` → `09_build_sub_final.py`.

## Đọc gì trước

1. **PIPELINE.md** — cách làm từng bước, tham số train, các con số đo được, lỗi đã gặp.
2. **INTENT.md** — mô hình text và luật OOV (phần "ăn điểm" nhiều nhất của intent).
3. `scripts/` — code có chú thích tiếng Việt, đọc theo số thứ tự.
