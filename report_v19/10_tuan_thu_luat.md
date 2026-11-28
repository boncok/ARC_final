# 10 — Đối chiếu tuân thủ luật (điều 4–7) và nguồn gốc mô hình

Ngày lập: 2026-11-18 (ngày cuối vòng loại theo timeline `work/rules.txt`:
vòng loại 09/11–18/11/2026, chung kết 29/11/2026).

Luật đối chiếu (bản người dùng cung cấp ngày 18/11):

> 4. Không được khai thác nhãn của tập dữ liệu kiểm tra ẩn.
> 5. Không được sử dụng nhiều tài khoản để thao túng bảng xếp hạng.
> 6. Dữ liệu bên ngoài và mô hình huấn luyện trước phải được khai báo đầy đủ
>    (chỉ được dùng ở VÒNG CHUNG KẾT).
> 7. Các đội phải lưu giữ mã nguồn, notebook, cấu hình huấn luyện và mô hình
>    để phục vụ công tác xác minh.

---

## 1. Điều 4 — nhãn test ẩn: ✅ KHÔNG vi phạm

- Không có bất kỳ file nhãn test ẩn nào trong workspace; mọi suy luận trên test
  đều là **dự đoán của model**, không phải nhãn:
  `results/intent_test_predictions.csv` sinh bởi `analysis/textcnn_intent.py:147`
  (TextCNN tự train suy luận trên câu hỏi test).
- Train / KD / QAT / calibration chỉ dùng `work/ds_local` (ảnh được cấp, có nhãn
  train/val riêng). Không pseudo-label trên test ẩn (đúng cả slide trang 14:
  "không dùng dữ liệu test ẩn để train hoặc pseudo-label").
- Điểm LB (ảnh chụp v19/v20/v21) là feedback tổng hợp hợp lệ của Kaggle, dùng để
  hiệu chuẩn offset — không phải khai thác nhãn từng sample.
- Lưu ý vệ sinh đo lường (không phải luật 4): `mon92 ⊂ train` và `ds_all ⊃ vc`
  là leak nội bộ train/val, đã ghi ở `04_du_lieu_va_giao_thuc_do.md`; holdout
  trung thực là vc320.

## 2. Điều 5 — nhiều tài khoản: ✅ KHÔNG vi phạm

- Agent chỉ dựng file CSV cục bộ (`submission_kd_v19…v22.csv`); việc nộp do
  người dùng thực hiện trên **một tài khoản**.
- Tần suất nộp thưa (v19→v22 cách nhau nhiều ngày), dưới trần 4 submission/24h
  (slide trang 17).

## 3. Điều 6 — dữ liệu ngoài / pretrained: ❌ CÓ vấn đề ở nhánh detection

### 3.1. Dữ liệu: ✅ chỉ dùng dữ liệu ban tổ chức cấp

- 6.000 ảnh + 6.000 câu hỏi intent (`04_du_lieu_va_giao_thuc_do.md` §1).
  `ds_local`, `ds_all`, `mon92`, `vc` đều là phân hoạch lại của tập được cấp.
- Không tải/thêm ảnh ngoài; calibration QAT/PTQ lấy từ `ds_local/images/train`.

### 3.2. Intent TextCNN: ✅ train from scratch

- `analysis/textcnn_intent.py:67`: `nn.Embedding(vocab_size, emb, padding_idx=0)`
  — khởi tạo ngẫu nhiên, train trên 6.000 câu được cấp, không vector ngoài.
  41.429 tham số, val_acc 1.0.

### 3.3. Detection: ❌ mang tri thức COCO (pretrained)

Chuỗi nguồn gốc đã xác minh trên đĩa:

```
COCO YOLO11s / YOLO11m  (qual_work, REPORT_QUALIFIER.md:23–25;
                         SLIDE_COMPARISON.md:41 "COCO YOLO11m, đã ghi rõ")
   └─ q_kd2 (P3-P5)
        └─ qual_work/p2/transfer_p2.py  (transfer weight sang P2-P4,
           tầng P2 mới khởi tạo ngẫu nhiên)
             └─ kd6_p2_hp32_init.pt → q_p2a → models/p2s_a.pt (soup)
                  └─ các run liteA…liteM → soup_v18 → submission v19
Teacher: models/teacher_q_m320_best.pt = YOLO11m fine-tune từ COCO
   └─ KD (kd_aligned / kd_aligned2 / kd_v20) cho mọi run q_v20*
        └─ q_v20e/best.pt (0.9897) → submission v22 → QAT v2 → int8
```

- v19/v20/v21: COCO đi vào cả **weight khởi tạo** (transfer) lẫn **teacher KD**.
- v22 (`q_v20e`): khởi tạo ngẫu nhiên từ YAML (`work/build_lite_init.py`)
  **nhưng** học từ teacher COCO qua KD ⇒ vẫn mang tri thức ngoài.
- QAT v2 và mọi bản export int8/int16 hiện tại: kế thừa nhánh trên.

Theo chữ nghĩa điều 6 ("chỉ được dùng ở VÒNG CHUNG KẾT"), các submission
vòng loại hiện tại **không hợp lệ** dù đã khai báo.

### 3.4. Mâu thuẫn tài liệu cần lưu ý

- Slide đề thi (`work/rules.txt` trang 5): "Pretrained: Được dùng, phải khai
  báo" — **không** giới hạn vòng.
- Trang luật người dùng chụp (điều 6): pretrained + dữ liệu ngoài **chỉ được
  dùng ở chung kết**.
- Báo cáo này lấy bản nghiêm ngặt (điều 6) làm chuẩn theo chỉ đạo "tuân thủ
  luật"; mâu thuẫn cần được hỏi ban tổ chức nếu có kênh, nhưng không chờ được
  vì hôm nay là ngày cuối vòng loại.

## 4. Điều 7 — lưu trữ minh chứng: ✅ đầy đủ

| Loại | Vị trí |
|---|---|
| Mã nguồn train/KD/export | `work/*.py`, `solution/`, `export/`, `analysis/`, `qual_work/` |
| Cấu hình huấn luyện | `work/runs/*/args.yaml` (mọi run), `configs/*.yaml` |
| Lịch sử metric | `work/runs/*/results.csv` |
| Mô hình | `work/runs/*/weights/*.pt`, `work/soups/`, `models/`, `export/qat/*.pt` |
| Submission + validator | `submission_kd_v*.csv`, `work/v20_check.py` |
| Báo cáo phân tích | `report_v19/01…10` |
| Luật gốc | `work/rules.txt`, ảnh chụp điều 4–7 |

Không xóa/sửa đè bất kỳ artifact nào (quy tắc read-only của phiên phân tích).

## 5. Phương án hành động

### A. Tuân thủ nghiêm ngặt cho vòng loại (khuyến nghị)

1. Train liteC **from scratch** (init ngẫu nhiên `build_lite_init.py`),
   **không teacher COCO**, chỉ 6.000 ảnh được cấp; recipe augmentation giữ
   nguyên như `train_v20.py` (bỏ `distill_model`).
2. Đo vc320 trung thực, dựng `submission_kd_v23.csv` bằng `work/v20_build.py`
   + `v20_check.py`; nộp trước hạn 18/11.
3. Kỳ vọng: điểm thấp hơn nhánh COCO-KD (đo thật, không hứa hẹn); phần chênh
   là cái giá của hợp lệ.
4. Nhánh COCO-KD (q_v20e 0.9897 + QAT int8) **giữ nguyên cho chung kết**,
   kèm khai báo đầy đủ mục 6.

### B. Giữ v22 + khai báo (theo slide)

- Khai báo teacher COCO YOLO11m + chuỗi transfer YOLO11s/m; chấp nhận rủi ro
  bị xử lý nếu trang luật điều 6 là bản áp dụng.

### Khai báo pretrained (dùng cho chung kết hoặc phương án B)

- `models/teacher_q_m320_best.pt`: YOLO11m khởi tạo từ COCO (ultralytics),
  fine-tune trên 6.000 ảnh được cấp.
- Chuỗi `qual_work` (YOLO11s/m COCO) → transfer P2-P4 → soup khởi tạo vòng loại.
- Framework: ultralytics 8.4.198 stock (không phải mô hình pretrained).
- Dữ liệu ngoài: **không**.

## 6. Trạng thái thực thi

- [x] Audit điều 4, 5, 7 + nguồn gốc dữ liệu/TextCNN.
- [x] Xác minh nhánh COCO của detection (transfer_p2.py, SLIDE_COMPARISON.md).
- [x] Chốt phương án: **B — giữ v22 + khai báo pretrained** (người dùng quyết
      định 18/11, đã biết rủi ro điều 6). Khai báo đầy đủ:
      `11_khai_bao_pretrained.md`.
- [ ] Phương án A (from-scratch) giữ làm dự phòng nếu ban tổ chức bác B.
- [x] QAT v2 hoàn tất 01:34 18/11 (best val 0.06473 @ep29, 40.2 phút);
      chuỗi export int8 chạy nền, kết quả ghi vào `09_int8_v2.md` §7.