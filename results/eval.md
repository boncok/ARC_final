# Model ≤ 200k tham số (distillation) — bảng điểm cập nhật

> **BẢN NỘP CUỐI CÙNG** (sau tài liệu này): `models/soup_kd3_c_FINAL.pt` —
> soup q_kd2+q_kd3, **mAP50 val sạch 0,9325** / mAP50-95 0,7423, 199.253 params.
> Bảng dưới đây dừng ở mốc q_kd2 (0,9274); bảng đầy đủ ở `../README.md` mục 6.

Cấu hình suy luận **hợp lệ theo slide 5**: input **320×240**, **không TTA/ensemble**,
conf 0,0005, NMS IoU 0,65, max 100 box/ảnh. Đánh giá trên **val sạch** (320 ảnh
không gần-trùng train, trong 600 ảnh val).

## Bảng kết quả

| Model | Params | val sạch mAP50 | mAP50-95 | Điểm S ước tính | LB thật |
|---|---|---|---|---|---|
| YOLO11m 20M (không ràng buộc, 448+TTA) | 20.058.405 | 0,9990 | 0,9604 | ≈ 99,9 | chưa nộp |
| YOLO11t 146k — train thường | 146.001 | 0,6299 | 0,4421 | ≈ 74,1 | – |
| YOLO11t 197k — KD ep~146 | 197.469 | 0,9066 | 0,6967 | ≈ 93,5 | **92,95** ✅ |
| YOLO11t 197k — KD ep231 | 197.469 | 0,9153 | 0,7054 | ≈ 94,1 | – |
| **YOLO11t 199k — KD 300 ep + hậu xử lý** | **199.253** | **0,9274** | 0,7300 | ≈ **94,4** | chờ nộp |

**Hiệu chuẩn thực đo**: val sạch 0,9066 ↔ LB 92,95 ⇒ mAP50 test ≈ 0,8993, tức
val sạch **lạc quan ~0,007**. Dùng offset này: 0,9274 → test ≈ 0,920 → S ≈ 94,4.

## Diễn biến các run

| Run | Epochs | Cấu hình | val sạch mAP50 |
|---|---|---|---|
| q_kd1 | 11 → 65 → 119 → 186 → **231** | KD từ YOLO11m 20M, batch 64, 18,8 s/ep | 0,616 → 0,874 → 0,908 → 0,916 → 0,9182 |
| q_kd2 | 300 (best 285) | fine-tune nối dài, lr 0,002, mosaic 0,3 | **0,9258** (in-train 0,9337) |
| q_kd2 + hậu xử lý | – | conf 0,0005 · NMS 0,65 | **0,9274** |

Đường cong q_kd2 gần như bão hoà từ epoch ~230 (0,9329) tới 285 (0,9337), 300 (0,9333).

## Hậu xử lý: đã tối ưu và đã kiểm định

| Cấu hình | val sạch mAP50 |
|---|---|
| NMS IoU 0,70 (mặc định Ultralytics) | 0,9258 |
| NMS IoU 0,65 | 0,9269 |
| **NMS IoU 0,65 + conf 0,0005** | **0,9274** |
| Tối ưu riêng từng lớp (conf/iou/scale biên) | 0,9301 (fit) → **0,9271 (hold-out)** |

**Kết luận quan trọng**: tối ưu theo lớp **không tổng quát hoá**. Kiểm định chia đôi
val sạch (fit nửa A → đo nửa B và đảo lại): global 0,9276 vs per-class 0,9271
⇒ **Δ = −0,0005**. 320 ảnh quá ít để chọn 4 siêu tham số cho mỗi lớp. Dùng cấu hình
toàn cục đơn giản.

## AP50 theo lớp (val sạch, conf 0,001 / IoU 0,65)

| Lớp | AP50 | Ghi chú |
|---|---|---|
| box | 0,966 | dễ nhất (64×67 px) |
| bottle | 0,951 | |
| book | 0,945 | |
| cup | 0,914 | |
| phone | 0,916 | |
| mouse | 0,910 | |
| toy_car | 0,885 | khó nhất (25×23 px) |

## Dư địa còn lại

Giáo viên (20M) đạt 0,9990 ⇒ **khoảng cách 0,07 là do dung lượng 199k**, không do
thiếu dữ liệu hay giáo viên. Hướng còn lại: kiến trúc **có mức P2 (stride 4)** cho
vật thể nhỏ — 40,4% box < 32×32 px. Đã dò được cấu hình vừa 200k:
`depth 1,75 · width 0,11 · maxch 64 · P2-P5 = 199.644 params`.
Hạn chế: giáo viên hiện tại chỉ có 3 mức (P3-P5) nên **không distill trực tiếp được**
(cần patch để chỉ distill 3 mức khớp), và train từ đầu chỉ đạt ~0,63.

## File

| File | Nội dung |
|---|---|
| `models/q_kd2_best.pt` | checkpoint tốt nhất (199.253 params, val sạch 0,9258) |
| `models/q_kd_v2_best.pt` | checkpoint ep231 (0,9153) |
| `models/q_kd1_best.pt` | bản đã nộp, LB 92,95 |
| `models/q_tiny_best.pt` | train thường 146k (đối chứng) |
| `results/submission_kd_v5.csv` | **bản nộp khuyến nghị** (global postproc) |
| `results/submission_kd_v4.csv` | bản per-class (hold-out kém hơn, không khuyến nghị) |
| `results/submission_kd_v3.csv` | bản không hậu xử lý thêm |
| `logs/q_kd1_results.csv`, `logs/q_kd2_results.csv` | log 240 + 300 epoch |
| `configs_yolo11t_199k.yaml` | kiến trúc (depth 1,75 · width 0,13 · maxch 96) |


---

## Cập nhật cuối (sau khi q_kd3 xong và làm soup)

| Model | Epochs | val sạch mAP50 | mAP50-95 |
|---|---|---|---|
| q_kd2 (fine-tune 300 ep) | 300 | 0,9274 | 0,7300 |
| q_kd3 (fine-tune 5.680 ảnh, 120 ep) — best | 120 | 0,9281 | **0,7767** |
| q_kd3 — last | 120 | 0,9286 | 0,7764 |
| soup(q_kd2 best, q_kd3 last) 50/50 + hậu xử lý | – | **0,9325** | 0,7423 |

Sweep trên soup: conf 0,0005 · NMS IoU 0,65 · max_det 100 → 0,9325.
Kiểm định hold-out 160/160: soup A 0,9357 / B 0,9302 vs q_kd3 đơn A 0,9302 / B 0,9276
⇒ soup thắng cả hai nửa.

`q_kd1_best.pt` trong package đã unwrap khỏi `DistillationModel` (bản gốc bọc giáo viên,
812.117 params khi đếm — không hợp lệ); student sạch = 199.253 params, mAP50 0,9163 ở cấu hình nộp (0,9152 với conf 0,001 · IoU 0,7).
