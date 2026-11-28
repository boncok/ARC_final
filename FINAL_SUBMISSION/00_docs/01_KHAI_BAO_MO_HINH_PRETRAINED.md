# Khai báo mô hình pretrained và dữ liệu bên ngoài

## 1. Mô hình pretrained đã sử dụng

| Vai trò | Tên model | Nguồn / Weight | Có nằm trong firmware? |
|---|---|---|---|
| **Teacher (KD)** | YOLO11m (COCO 80 lớp) - Ultralytics | `yolo11m.pt` chính thức; bản đã chưng cất sang 7 lớp: `02_training/models/teacher_q_m320_best.pt` (40,5 MB) | **Không** (chỉ dùng lúc train) |
| **Khởi tạo detector** | Kiến trúc tự định nghĩa `yolo11_p2_liteC.yaml` | trọng số khởi tạo ngẫu nhiên, lưu ở `02_training/detect/relu6_init.pt` (1,19 MB) | Có (đầu chain) |
| **Intent** | TextCNN tự viết (`02_training/intent/textcnn_intent.py`) | train from scratch, không pretrained | Có |

* Detector **không** nạp weight COCO pretrained trực tiếp; chỉ dùng teacher YOLO11m-COCO để chưng cất trong lúc train.
* **Weight pretrained đã kèm ngay trong bộ nộp** (không cần tải thêm):
  * `02_training/models/teacher_q_m320_best.pt` - 40,5 MB - sha256 `ec7d38d4154af012509991f0023c82ae107d6b2478c8fd0e95c3fba1cdd4a21c`
  * `02_training/detect/relu6_init.pt` - 1,19 MB (khởi tạo ngẫu nhiên, đầu chain) - sha256 `5b94f9b3dceb20fc62de38164b6d960495148961b35fe17a5ba8c3f5b8a1fa84`
  * Nếu BTC yêu cầu link ngoài: chỉ cần upload 2 file trên lên Google Drive và dán link vào đây;
    file gốc YOLO11m-COCO (`yolo11m.pt`) lấy từ bản phát hành chính thức của Ultralytics.
  * SHA-256 mọi file trong bộ nộp: xem `SHA256SUMS.txt` ở gốc thư mục.

## 2. Dữ liệu bên ngoài đã dùng

| Nguồn | Nội dung | Số ảnh | Cách dùng |
|---|---|---|---|
| **BTC cấp** | ảnh 7 lớp + nhãn YOLO, `intent_train.csv`/`intent_test.csv` | 6.000 ảnh → phân hoạch lại thành `ds_local` (5.680) + `ds_all` (320) + `val_vc` (320) | train + val |
| **COCO 2017 train2017** | ảnh thật, map 5 lớp: bottle(44)→0, cup(47)→1, cell phone(67)→2, book(73)→3, mouse(64)→4 | 2.500 ảnh có vật + 2.500 ảnh negative | train (miền thật) |
| **Wikimedia Commons** | ảnh thật tải bằng API (`02_training/detect/fetch_commons.py`), lọc tay | 399 ảnh positive | train |
| **Ảnh lỗi của nhóm** | 2 ảnh chụp thật mà model cũ bỏ sót, gán nhãn tay | 2 ảnh | train (hard negative) |
| **Tổng hợp tự sinh** | `synth2.py` (nền web + vật crop) 3.000 ảnh; `synth3.py` (nền in-domain đã inpaint box + vật crop sát biên, xoay ±25°, perspective) 4.000 ảnh | 7.000 ảnh | train |

* **Không** dùng ảnh test ẩn, **không** pseudo-label trên dữ liệu test.
* 320 ảnh `val_vc` **không** nằm trong bất kỳ split train nào.
* Giấy phép: COCO (annotations CC-BY 4.0; ảnh theo giấy phép từng ảnh Flickr gốc), Wikimedia Commons (CC0/CC-BY/CC-BY-SA tuỳ ảnh, dùng nội bộ để huấn luyện).
* Truy vấn gốc khi tải ảnh Commons: xem `02_training/detect/fetch_commons.py`; manifest huấn luyện đầy đủ: `01_dataset/train_da2.txt`.

## 3. Thành phần model nộp bài (đối chiếu file)

| File | Vai trò | Kích thước |
|---|---|---|
| `02_training/models/model_FINAL_detector_qat_da4.pt` | checkpoint detector (FP32, để tái lập/export) | 1.187.713 B |
| `02_training/models/model_FINAL_da4_int8.tflite` | detector INT8 (đúng bản nạp vào firmware) | 388.312 B |
| `02_training/models/det_model.cc` | mảng C của detector (nạp vào firmware) | – |
| `02_training/intent/textcnn_int8.tflite` | intent INT8 | 206.504 B |
| `02_training/intent/textcnn_model.cc` | mảng C của intent (nạp vào firmware) | – |
| `02_training/models/chain/*.pt` | 5 checkpoint trung gian của chain | ~1,19 MB/file |
| `03_firmware/prebuilt/esp32s3_infer.bin` | firmware đã build và đã nạp lên board | 1.632.416 B (sha256 `ea1fb70056fce86dd4be6488d94dbcc77bcb2a99bd049339fb3cd178f6b034e0`) |
