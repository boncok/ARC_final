# Báo cáo tái hiện & phân tích `submission_kd_v19.csv`

> **Phạm vi:** báo cáo này được dựng bằng cách **chỉ đọc** session đính kèm
> (`f697f43d-…txt`, 24.138 dòng) và toàn bộ mã nguồn / log / checkpoint / CSV trong
> `FINAL_VONG_LOAI`. **Không một file dữ liệu nào bị sửa, ghi đè hay xoá.**
> Toàn bộ nội dung mới nằm trong thư mục riêng `report_v19/` này.
>
> Ngày lập báo cáo: 2026-11-16. Mọi số liệu đều được kiểm chứng lại độc lập trên đĩa
> (xem cột "bằng chứng" trong từng mục), không chỉ chép từ session.

---

## 1. Tóm tắt một câu

`submission_kd_v19.csv` là đầu ra của **một model YOLO11 tự thiết kế 196.749 tham số**
(`work/runs/q_liteN/weights/last.pt`), suy luận **một lần, không TTA / không ensemble**
trên 4.000 ảnh test 320×240, hậu xử lý NMS-per-class IoU 0.65 + top-100 box/ảnh,
ghép với 4.000 nhãn intent từ một TextCNN đã đóng băng từ 09/11.

> **Cập nhật vòng v20 (sau khi v19 đạt LB 98.49687):** đã dựng
> `submission_kd_v20.csv` từ model **liteC 197.433 tham số**
> (`work/runs/q_v20d/weights/last.pt`), recipe kiểm chứng **0.9896 mAP50 held-out**
> (so 0.9829 của v19, **+0.0067**), ước lượng **LB ≈ 98.97–99.11**.
> Toàn bộ cách dựng + số liệu: [08_model_v20.md](08_model_v20.md).
> Mục tiêu mAP50_test > 0.99 **chưa đạt** và được giải thích bằng số ở mục 8.10.

---

## 2. Thông số chốt của v19

| Hạng mục | Giá trị | Bằng chứng |
|---|---|---|
| File | `submission_kd_v19.csv`, 6.741.366 byte, 8.001 dòng (8.000 bản ghi) | `ls`, `wc -l` |
| Model nguồn | `work/runs/q_liteN/weights/last.pt` (epoch 240/240) | lệnh build trong session, dòng 23951 |
| Tham số | **196.749** (trần 200.000) | `work/logs/q_liteN.log`: `[lite-trainer] total params=196749` |
| Kiến trúc | `configs/yolo11_p2_liteB.yaml` + head `DetectLite` (box 24 / cls 40 / depthwise) | `work/lite_head.py`, `work/lite_trainer.py` |
| Stride detect | [4, 8, 16] → grid 80×80, 40×40, 20×20 (8.400 anchor @320) | `export/out/export_meta.json` |
| Input suy luận thực tế | **256×320** (ảnh 320×240 + 8 hàng xám 114 trên + 8 dưới) | `export/out/export_meta.json`: `pad_rows: 8, pad_value: 114` |
| TTA / ensemble | Không (`tta=False`, 1 model) | `solution/lib/detlib.py:26` |
| Ngưỡng | conf 0.0005 · NMS IoU 0.65 · max_det 100 | `work/logs/build_v19.log` |
| Số box | **91.163** (22,8 box/ảnh) · 25.172 box ≥ 0,5 | kiểm chứng độc lập bằng script stdlib |
| Box ngoài biên / ảnh rỗng | 0 / 0 · max 100 box/ảnh | `work/check_v18.py` (đã trỏ sang v19) |
| Intent | LOCATION 802 · LIST 800 · EXIST 800 · COUNT 800 · OUT_OF_SCOPE 798 | `results/intent_test_predictions.csv` |
| clean-val mAP50 / 50-95 | 0,9851 / 0,8864 (**lạc quan — xem mục 4**) | `work/logs/eval_liteN.txt` |
| LB kỳ vọng | 98,45 – 98,6 (chưa nộp tại thời điểm session kết thúc) | session dòng 24068 |

---

## 3. Chuỗi dẫn tới v19 (rút gọn)

```
teacher yolo11m (40,5 MB, chỉ dùng lúc train)
        │  KD feature/logit
        ▼
init_liteA.pt ──► q_liteA (280ep) ──► v15  LB 97.92021
        │  rebalance dung lượng: head 55k → 23k, body 144k → 173k
        ▼
init_liteB.pt ──┬──► q_liteE (280ep) ──► q_liteF (120ep) ──► soup_v17 ──► q_liteG (120ep)
                │                                                          │
                └──► q_liteH (400ep, kill @ep136)                          │
                            │            └──────────┬───────────────────────┘
                            │                       ▼
                            │              soup_v18 (= v17, LB 98.33553)
                            │  resume thất bại → fine-tune lịch mới
                            ▼
                     q_liteI (200ep)  ❌ 359.253 params (head bị dựng lại thành Detect)
                            │  chỉ giữ body tốt
                            ▼
                     q_liteK (160ep, head lite hợp lệ) ──► v18  (89.298 box)
                            │
                            ▼
                     q_liteM (160ep)
                            │
                            ▼
                     q_liteN (240ep, 6.000 ảnh) ──► **v19**  (91.163 box)
                            │
                            ▼
                     q_liteO (cls 47, 199.710 params) — HUỶ ở ep18/240
```

`soup_v18` là kết quả greedy soup trên các checkpoint nhánh liteF/G/H
(`work/soup_search.py`); log gốc của lần soup này không còn trong `work/logs/`
nên thành phần chính xác không kiểm chứng lại được. Nó **không** liên quan tới
`submission_kd_v19.csv` — xem cảnh báo đặt tên ở [01 mục 5.4](01_quy_trinh_dung_v19.md).

Chi tiết đầy đủ + lệnh chính xác: [01_quy_trinh_dung_v19.md](01_quy_trinh_dung_v19.md).

---

## 4. Năm phát hiện quan trọng nhất (phản biện session)

Đây là phần giá trị nhất của báo cáo. Session có **ba nhận định sai** và **hai khoảng trống**
ảnh hưởng trực tiếp tới cách diễn giải điểm số.

| # | Phát hiện | Mức độ | Bằng chứng |
|---|---|---|---|
| **F1** | **`IMGSZ=240x320` không hề có tác dụng.** Ultralytics `check_imgsz(..., max_dim=1)` âm thầm rút gọn về `320`. Cả `q_liteM` và `q_liteN` **đều train ở canvas vuông 320×320**, giống hệt `q_liteK`. Nhận định "train native 240×320 giúp +0,0024 mAP50-95" là **sai nguyên nhân**. | Nghiêm trọng | `work/logs/q_liteM.log` & `q_liteN.log`: `WARNING updating to 'imgsz=320'` |
| **F2** | **Split `mon` (92 ảnh) KHÔNG held-out.** 92/92 ảnh mon nằm trong tập train của cả `ds_local` và `ds_all`. Số "mon held-out 0,9888" ở tin nhắn cuối session là **điểm trên tập train**, không phải kiểm chứng độc lập. | Nghiêm trọng | đếm giao tập bằng script: `mon_in_train = 92` |
| **F3** | **clean-val 320 ảnh bị leak hoàn toàn ở liteN.** `ds_all/images/train` = `ds_local` train ∪ vc, và 320/320 ảnh clean-val nằm trong đó. Vậy 0,9851 của liteN **không so sánh được** với 0,9825 của liteK / 0,9829 của liteM (hai số này mới là held-out thật). | Nghiêm trọng | `clean_in_ds_all_train = 320`, `clean_in_ds_local_train = 0` |
| **F4** | **Lệch phân bố padding train ↔ suy luận vẫn còn.** Train: canvas 320×320 (~40 hàng xám mỗi phía). Suy luận: 256×320 (8 hàng xám mỗi phía). Cùng tỉ lệ scale nhưng khác lượng ngữ cảnh xám → số đo val không nằm trong chế độ của submission. | Trung bình | `ultralytics/engine/trainer.py:361` vs `nn/backends/pytorch.py:68` + `engine/model.py:543` |
| **F5** | **Bộ export edge không khớp v19.** `export/out/model_int16.tflite` sinh từ `work/soups/soup_v18.pt` (= model của v17/v18), không phải liteN. Ngoài ra nó là **int16 activation + int8 weight**, không phải INT8 thuần (INT8 thuần mất 0,25 mAP50). | Trung bình | `export/out/export_meta.json`: `"weights": ".../soup_v18.pt"` |

Hệ quả thực dụng: **không có ước lượng held-out tin cậy nào cho liteN** trong session.
Cách duy nhất để biết v19 hơn v18 bao nhiêu là **nộp LB**, hoặc dựng lại một split sạch
(xem khuyến nghị R1).

---

## 5. Mục lục báo cáo

| File | Nội dung |
|---|---|
| [01_quy_trinh_dung_v19.md](01_quy_trinh_dung_v19.md) | Tái hiện từng bước: bảng 10 run, lệnh train/build chính xác, log xác nhận, mốc LB |
| [02_kien_truc_va_ngan_sach_tham_so.md](02_kien_truc_va_ngan_sach_tham_so.md) | YAML liteB, `DetectLite`, bảng phân bổ 196.749 tham số, các sweep dung lượng |
| [03_tham_so_huan_luyen.md](03_tham_so_huan_luyen.md) | Bảng hyperparameter đầy đủ, ánh xạ env → đối số, phân tích 5 file mã huấn luyện |
| [04_du_lieu_va_giao_thuc_do.md](04_du_lieu_va_giao_thuc_do.md) | Cấu trúc dataset, phân tích leak, giao thức đo, toán học letterbox/stride |
| [05_hau_xu_ly_va_file_submission.md](05_hau_xu_ly_va_file_submission.md) | Pipeline dựng CSV, NMS 2 tầng, nhánh intent, số liệu kiểm chứng v18 vs v19 |
| [06_phan_tich_phan_bien.md](06_phan_tich_phan_bien.md) | Cái gì vững / cái gì sai / rủi ro hợp lệ, phân tích nguyên nhân gốc |
| [07_khuyen_nghi_uu_tien.md](07_khuyen_nghi_uu_tien.md) | 8 khuyến nghị xếp theo ROI, kèm lệnh cụ thể và tiêu chí chấp nhận |
| [08_model_v20.md](08_model_v20.md) | **Vòng tối ưu sau v19 (LB 98.49687):** chẩn đoán teacher–student, kiến trúc liteC 197.433 params, KD v20 kèm cặp P2, hậu xử lý khoá bằng đo lường |
| [09_int8_v2.md](09_int8_v2.md) | **INT8 theo repo baseline:** nguyên nhân sụp đổ (SiLU outlier 119.6), QAT v2 clamp + fake-quant mọi cạnh, chuỗi export/verify, phương án dự phòng |
| [10_tuan_thu_luat.md](10_tuan_thu_luat.md) | **Audit luật điều 4–7 (18/11):** nhãn test ẩn ✅, multi-account ✅, lưu trữ ✅; detection mang COCO qua teacher KD ❌ điều 6; mâu thuẫn slide vs trang luật; phương án A/B |
| [11_khai_bao_pretrained.md](11_khai_bao_pretrained.md) | **Khai báo điều 6:** teacher COCO YOLO11m, chuỗi transfer vòng loại cũ, dữ liệu ngoài = không, phần from-scratch, minh chứng điều 7; quyết định B của người dùng |

---

## 6. Những gì đã kiểm chứng độc lập (không tin session)

Các phép kiểm tra sau được chạy **chỉ đọc** bằng Python stdlib (`-B`, không sinh `__pycache__`):

1. Đếm lại toàn bộ box / score / class / intent của `submission_kd_v18.csv` và
   `submission_kd_v19.csv` → khớp 100% với `work/check_v18.py` và log build.
2. Đọc header PNG của 4.000 ảnh test → **tất cả đúng 320×240**.
3. Đếm giao nhau giữa các split `train` / `vc` / `mon` của `ds_local` và `ds_all`
   → phát hiện F2, F3.
4. Đối chiếu `val_clean.txt` (320 dòng) với `ds_local/images/vc` → **trùng khớp hoàn toàn**.
5. Đọc `args.yaml` của 8 run + grep log để lấy cảnh báo `imgsz` → phát hiện F1.
6. Đọc mã ultralytics 8.4.198 đã cài (`check_imgsz`, `LetterBox.get_params`,
   `PyTorchBackend`, `Model.predict`) để suy ra kích thước tensor thực → phát hiện F4.
7. Tính lại `fitness = 0.1·mAP50 + 0.9·mAP50-95` từ `results.csv` của liteN
   → `best.pt` = **epoch 216**, không phải epoch 102 (epoch tốt nhất theo mAP50).
8. MD5 `best.pt` ≠ `last.pt` → hai file khác nhau, không phải lỗi ghi đè.