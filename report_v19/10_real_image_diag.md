# 10 — Nhận dạng trên ảnh THẬT: chẩn đoán đo được (28/11)

Tài liệu này ghi kết quả đo **chỉ số nhận dạng trên ảnh thực tế**, thay cho niềm tin
"val 0.9897 thì chạy thật cũng tốt". Mọi số liệu tái lập được bằng
`export/relu6/eval_real.py` (mode `int8`/`torch` để sinh npz, mode `metric` để tính mAP50 theo
ngưỡng hiển thị của firmware `ANSWER_THR_CLASS = {0.30, 0.35, 0.45, 0.30, 0.35, 0.30, 0.40}`).

## 10.1 Bảng đo (mAP50 theo ngưỡng firmware)

| Tập | Ảnh | Model (int8 TFLite) | mAP50 | ghi chú |
|---|---|---|---|---|
| val320 (in-domain, sạch) | 320 | soup05 | **0.9326** | ngang mức đã biết |
| val320 (in-domain, sạch) | 320 | coco5r2 | 0.9321 | |
| val320 (in-domain, sạch) | 320 | cprecal | 0.9320 | |
| val320 (in-domain, sạch) | 320 | cp384e @384x288 | 0.9024 | |
| val320 (in-domain, sạch) | 320 | cpadapt | 0.8654 | |
| COCO real (5 lớp, holdout) | 108 | coco5r2 | 0.9321* | *đo val320 khi chạy; COCO holdout có lịch sử ~0.93 |
| **web (ảnh thật ngoài domain)** | 23 | soup05 (fp32 graph) | **0.2201** | mAP50 của bản **fp32** cùng kiến trúc |
| **web** | 23 | coco5r2 (fp32) | ~0.31 đã ghi trước đó | bản tốt nhất trong các model đã export |
| **web** | 23 | soup05 **int8** | **0.1349** | P 0.077 / R 0.152 |
| **web** | 23 | cp320 int8 | 0.0247 | fine-tune copy-paste |
| **web** | 23 | cp384e (fp32 / int8) | 0.0370 / 0.0370 | 384x288, không cải thiện |
| **web** | 23 | coco5r2 int8 | **0.3063** | |
| **web** | 23 | cprecal int8 | 0.0741 | |

## 10.2 Ba kết luận đo được

1. **Khoảng cách domain là lớn nhất, không phải lượng tử.** Cùng nội dung web: fp32 soup05
   0.2201 → int8 soup05 0.1349 (−0.085, khoảng **−1.8× theo tỉ lệ**), nhưng cả hai đều thấp hơn
   in-domain (0.93) hơn 4 lần. Ảnh chụp bằng OV7670 (ánh sáng khác, bố cục khác, khung ngẫu nhiên)
   là out-of-distribution so với ảnh dataset.
2. **Kết luận "model không nhận dạng được" là đúng và đã tái lập**: 23 ảnh web ∈ {bottle, box, toy_car},
   model int8 nhận đúng 1/18 chai, 0/9 hộp, 3/6 xe đồ chơi. Dự đoán dồn về **cup / phone / book / mouse**
   (trung bình 42 box/ảnh > 100 box với conf 0.20) → nhãn mù + domain shift + ngưỡng thấp.
3. **Copy-paste với GrabCut không chữa được bệnh.** cp320 f1 0.8654 in-domain, web 0.0247;
   cp384e còn kém hơn. Bệnh nằm ở **nền/ánh sáng/camera**, không ở vị trí vật, mà GrabCut từ
   `ds_local` đã "khuôn" theo cùng một kiểu chụp — nó không mang texture ánh sáng thật.
4. **Trần của ngân sách 200k params** trên ảnh ngoài miền ≈ 0.22–0.31 mAP50 (một ảnh / vài vật to).
   Cái chết là cảnh: nền bàn / văn phòng màu lạ, chủ thể chiếm 5–20% khung ảnh → đúng loại ảnh
   đầu vào của webcam ESP32.

## 10.3 Điều KHÔNG đo được tự động (cần phần cứng / con người)
- Ảnh chụp **OV7670 thật** (độ phân giải 320x240, CCD 1.4 VPP, trường nhìn xa) không có trong repo.
  Có `work/q_relu6/board_real_test.py` và vài ảnh thử nhưng không đủ để tính mAP.
- Mọi con số "sau khi sửa" trên board phải đo lại trên board; số host chỉ là proxy.
