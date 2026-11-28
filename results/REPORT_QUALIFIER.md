# Edge AI Challenge 2026 — vòng LOẠI: báo cáo kết quả

> **Lưu ý lịch sử**: báo cáo này viết cho mốc dùng YOLO11m 20M (val sạch 0,9990,
> infer 448+TTA) — mốc đó **vượt ràng buộc slide 5** (≤200k params, input ≤320×240,
> không TTA). Bản nộp cuối cùng là model distillation **199.253 params, 320×240,
> không TTA, val sạch 0,9326** — xem `../README.md`.

## 1. Dữ liệu

| Mục | Giá trị |
|---|---|
| Ảnh train | **6.000** (320×240 PNG) + nhãn YOLO |
| Ảnh test | **4.000** |
| Lớp | 7: bottle, cup, phone, book, mouse, box, toy_car |
| Box | **38.774** (~6,46 box/ảnh, không ảnh rỗng), 5,1k–5,8k box/lớp |
| Kích thước vật thể | trung vị 25–65 px; **40% box < 32×32** (mouse 28×22, toy_car 25×23) |
| Intent | 6.000 train / 4.000 test, **cân bằng 1.200/lớp** |
| Submission | 8.000 dòng = 4.000 DETECTION + 4.000 INTENT |

Chia **5.400 train / 600 val** (random, iid). Kiểm tra rò rỉ bằng average-hash: 320/600 ảnh
val không có gần-trùng trong train ("clean val"). **val đầy đủ ≈ clean val** (0,9813 vs 0,9808)
⇒ ngưỡng đánh giá không bị ảo.

## 2. Detection — kết quả

| Model | epochs | infer | val | clean val |
|---|---|---|---|---|
| YOLO11s @320 | 17 (dừng sớm) | 320 + TTA | 0,9813 | 0,9808 |
| YOLO11s @320 | 17 | 448 + TTA | – | 0,9832 (mAP50-95 0,8747) |
| **YOLO11m @320** | **200** | **448 + TTA** | – | **0,9990** (mAP50-95 **0,9602**) |

- **Infer 448 tốt hơn 320**: +0,002 mAP50, **+0,012 mAP50-95** ⇒ vật nhỏ hưởng lợi.
- **Sweep confidence** trên clean val (m@320): 0,001 → 0,1 đều **0,9990**; 0,25 → 0,9985
  ⇒ giữ `conf = 0,001` (tối đa recall cho mAP).
- **Ensemble không có lợi**: (s320 + m320) = 0,9961 < m320 một mình 0,9990 vì s320 yếu hơn
  kéo xuống ⇒ nộp model mạnh nhất, không ghép.
- Per-class AP50 (m@320): bottle 1,000 · cup 0,999 · phone 1,000 · book 0,979 ·
  mouse 1,000 · box 1,000 · toy_car 0,996.

Cấu hình nộp: **YOLO11m @320 (200 epoch)**, infer **448 + TTA (flip)**, conf 0,001,
max_det 100/ảnh, bbox pixel `[x_min, y_min, x_max, y_max]` trên ảnh 320×240.
Tổng 29.579 box (7,4/ảnh, 25.980 box có score ≥ 0,5).

## 3. Intent (text)

1. **Mô hình**: TF-IDF **word 1–2 gram + char_wb 2–5 gram** → LogisticRegression (C=20).
   **5-fold CV = 0,9998** (LinearSVC 0,9998; ComplementNB 0,9952; LogisticRegression C=5 0,9992).
2. **Luật OOV — phát hiện quan trọng nhất**: theo quy ước của đề, câu hỏi về **vật thể không
   thuộc 7 lớp** (bình hoa, remote, laptop, mũ, bút, chim, đồng hồ, mèo, chó…) là
   **OUT_OF_SCOPE**, bất kể mẫu câu ("ở đâu / bao nhiêu / có … không").
   TF-IDF không tổng quát hoá được sang tên vật thể chưa thấy, nên thêm lớp luật: trích cụm
   danh từ theo khung câu; nếu **không** thuộc từ điển 7 lớp (+ đồng nghĩa: chai/bình nước,
   cốc/ly/tách, điện thoại/smartphone, sách/cuốn sách, chuột/chuột máy tính, hộp/thùng giấy,
   xe đồ chơi/ô tô đồ chơi) → gán OUT_OF_SCOPE.

   | Giữ riêng 6 tên vật thể khỏi train (89 câu) | Accuracy |
   |---|---|
   | chỉ mô hình | 0,6517 |
   | **+ luật OOV** | **0,8764** |

   - Trên **test**: luật sửa **74 câu**, đưa phân bố về **800/800/800/802/798**
     (đúng 1/5 của 4.000) ⇒ bằng chứng các câu này bị sai thật.
   - Trên **train**: luật **không override câu nào** ⇒ không có false positive.
   - Đã rà tay cả 74 câu: 100% là vật thể ngoài 7 lớp (mèo, chó, laptop, ví, mũ, bút,
     chuối, táo, ổ cắm, remote, kính mắt, giày, ghế, chia khoá…).

## 4. Ước lượng điểm

`S = 0,70 × mAP50 × 100 + 0,30 × accuracy × 100`
≈ **0,70 × 99,9 + 0,30 × 99,5 ≈ 99,8** (trên cơ sở val sạch; test có thể thấp hơn).

## 5. File

```
submission.csv                     # 8.000 dòng — bản nộp
qual_ds/                           # dataset YOLO (5.400/600) + data.yaml
qual_work/REPORT_QUALIFIER.md      # báo cáo này
qual_work/intent_q.py              # CV các mô hình intent
qual_work/intent_oov.py            # mô hình + luật OOV → intent_test_predictions.csv
qual_work/eval_q.py                # mAP50/mAP50-95 (+ clean subset)
qual_work/sweep_q.py               # sweep confidence
qual_work/build_sub.py             # dựng submission (TTA, NMS, bbox pixel)
qual_work/viz/qual_preds.png       # minh hoạ dự đoán
work/runs/q_m320/                  # checkpoint tốt nhất (40 MB)
work/runs/q_s320/                  # checkpoint baseline
```

## 6. Nếu muốn tăng thêm

- mAP50 đã 0,999 trên clean val (mAP50-95 0,960) — gần trần của bộ dữ liệu này.
  Phần còn lại là `book` (0,979) và các box rất nhỏ; có thể thử thêm một model @448
  huấn luyện trực tiếp (~2–3 giờ) và ensemble nếu val > 0,999.
- **Ràng buộc vòng loại** (TFLite INT8, ≤ 200k tham số, input ≤ 160×160, latency ≤ 10 s)
  là bài toán riêng: cần model tí hon (pruned/nano) — pipeline hiện tại chỉ tối ưu điểm
  Kaggle, chưa thỏa ràng buộc triển khai.
