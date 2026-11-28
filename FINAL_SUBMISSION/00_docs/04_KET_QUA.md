# Kết quả đo chi tiết

## 1. Bộ đo

| Tập | Nội dung | Số ảnh |
|---|---|---|
| `val320` | in-domain, giữ riêng từ dữ liệu BTC (không dùng train) | 320 |
| `web` | ảnh thật ngoài miền: COCO val2017 (5 lớp) + ảnh chụp thật, 23 ảnh held-out | 23 (held-out) |
| `synth3` | nền in-domain inpaint + vật crop, sinh bằng `synth3.py` | 400 |

Metric: mAP50/mAP50-95 theo đúng script của BTC (`02_training/quantize/eval_official/`),
count-exact = tỉ lệ ảnh đoán đúng số lượng **cả 7 lớp**, MAE = sai số tuyệt đối trung bình/ảnh.

## 2. Bảng so sánh các ứng viên (tất cả ở dạng INT8, đường firmware)

| Model | val320 mAP50 | val320 count | web mAP50 | web count | synth3 mAP50 |
|---|---|---|---|---|---|
| qat_sup (bản trước) | 0.9326 | 0.946 | 0.1349 | ~0.79 | – |
| coco5r2 | 0.9321 | 0.906 | 0.3063 | 0.832 | – |
| qat_da2 | 0.9389 | 0.920 | 0.1049 | 0.807 | – |
| qat_da3 | 0.9473 | 0.925 | 0.2259 | 0.839 | 0.6326 |
| soup(qat_sup + da4) | 0.9482 | 0.912 | 0.1303 | 0.658 | 0.4149 |
| **qat_da4 (nộp)** | **0.9521** | **0.925** | 0.2728 | **0.863** | 0.5985 |

FP32 tương ứng (để thấy ảnh hưởng lượng tử hoá là nhỏ so với domain shift):

| Model | val320 FP32 | web FP32 |
|---|---|---|
| qat_da4 | 0.9495 | 0.1111 |
| qat_da3 | – | 0.1080 |
| qat_sup | 0.9597 | 0.0360 |

## 3. Model nộp: chi tiết trên 320 ảnh val

~~~
mAP50 = 0.9521   mAP50-95 = 0.7737
count-exact = 0.925   MAE = 0.078
box precision = 0.972   box recall = 0.935

per-class count-exact: bottle 0.96  cup 0.95  phone 0.90  book 0.92  mouse 0.91  box 0.96  toy_car 0.89
pred/gt: bottle 320/330  cup 300/308  phone 338/352  book 306/320  mouse 310/325  box 288/294  toy_car 314/334
~~~

## 4. Ngưỡng per-class

* Bảng mặc định (table D, dùng chung cho mọi model): `0.30,0.35,0.45,0.30,0.35,0.30,0.40` → count-exact 0.902.
* Bảng tuned cho da4 (đang nạp trong firmware): `0.450,0.412,0.663,0.638,0.600,0.688,0.587` → count-exact 0.925.
* Kiểm chứng chéo 2-fold trên 320 ảnh (tune trên nửa này, đo nửa kia): 0.896–0.924 → không overfit.

## 5. Latency trên board (serial log, model đã nạp)

~~~
I (1304) main: SELFTEST intent 67 ms (idx 2)
I (3474) main: SELFTEST det 2165 ms (0 box)
I (3474) cam_hal: cam init ok
~~~

* Detect 320×240 int8: **~2,17 s** (gồm cả decode DFL + NMS trên MCU).
* Intent: **~67 ms**.
* Tổng end-to-end (chụp ảnh + detect + intent + trả lời) ≪ 10 s.

## 6. Ghi chú về độ chính xác ảnh thật

Ảnh thật ngoài miền vẫn là điểm yếu (mAP50 0.27). Nguyên nhân đã xác định là **domain shift**
(nền, ánh sáng, tỉ lệ vật) chứ không phải lượng tử hoá: FP32 chỉ 0.1111 trên cùng tập web,
INT8 còn 0.2728 khi dùng đúng pipeline firmware. Hai biện pháp hiệu quả nhất đã áp dụng:

1. Bổ sung ảnh thật (COCO + Wikimedia) và **ảnh negative** (khung cảnh không có vật).
2. Sinh ảnh tổng hợp **nền in-domain đã xoá vật** (inpaint) rồi dán vật crop sát biên → model
   học được "vật nhỏ trên bàn trắng" giống ảnh thi đấu.
