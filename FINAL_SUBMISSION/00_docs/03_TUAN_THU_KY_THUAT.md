# Đối chiếu quy định kỹ thuật của BTC

| # | Quy định | Giá trị của bộ nộp | Đạt | Cách kiểm chứng |
|---|---|---|---|---|
| 1 | Số tham số mỗi model **≤ 200.000** | detector **197.433**; intent **192.485** | ✅ | `02_training/intent/metrics.json`; `train_qat_sup.py` có `assert p <= 200_000` |
| 2 | Model INT8 **≤ 1,5 MB** | detector **388.312 B**; intent **206.504 B**; tổng **594.816 B** | ✅ | `ls -l 02_training/models/model_FINAL_da4_int8.tflite 02_training/intent/textcnn_int8.tflite` |
| 3 | Input **≤ 320×240** | 320×240 RGB888 (tensor 1×240×320×3) | ✅ | `03_firmware/esp32s3_infer/main/model_config.h`: `#define DET_INPUT_H 240` / `#define DET_INPUT_W 320` |
| 4 | **Không ensemble / TTA** | 1 model detect + 1 model intent, 1 forward mỗi ảnh | ✅ | `03_firmware/esp32s3_infer/main/infer.cc` |
| 5 | Latency **≤ 10 s / câu** | det 2.165 ms + intent 67 ms + decode/NMS trên MCU | ✅ | serial log khi boot (xem `03_firmware/README.md`): `SELFTEST det 2165 ms`, `SELFTEST intent 67 ms` |
| 6 | Pretrained được dùng nhưng **phải khai báo** | teacher YOLO11m-COCO (không nằm trong firmware) | ✅ | `00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md` |
| 7 | **Không** train / pseudo-label trên test ẩn | chỉ dùng ảnh BTC cấp (train+val công khai), COCO train2017, Wikimedia, ảnh tự chụp, ảnh tự sinh | ✅ | `01_dataset/train_da2.txt` (manifest đầy đủ) |
| 8 | Firmware nộp = **bản dùng để thi đấu** | `03_firmware/prebuilt/esp32s3_infer.bin` build từ `03_firmware/esp32s3_infer/` trong bộ nộp | ✅ | sha256 binary ghi trong `SHA256SUMS.txt`; build lại từ source cho ra cùng model |
| 9 | Code **chạy end-to-end, tái lập được** | 6 bước trong `00_docs/02_TAI_LAP_END_TO_END.md`; đã chạy lại bước đánh giá ngay trong bộ nộp | ✅ | mục 5 của `00_docs/README.md` |
| 10 | Toàn bộ dữ liệu huấn luyện trong **1 folder con** | `01_dataset/` (17.399 ảnh + 320 val + intent CSV + manifest) | ✅ | `01_dataset/README.md` |

## Chi tiết kỹ thuật đáng lưu ý

* **Bộ nhớ trên chip**: `DET_ARENA_KB 1536`, `TXT_ARENA_KB 256` (PSRAM). Model detect
  (388 KB) + intent (207 KB) nằm trong flash dạng mảng C (`.rodata`), không chiếm RAM.
* **Ngưỡng**: `ANSWER_THR_CLASS` per-class trong `main/logic.c` (tuned trên 320 ảnh val,
  kiểm chứng chéo 2-fold: count-exact 0.896–0.924 so với 0.902 của bảng ngưỡng mặc định).
  `LIST_THR 0.25f` dùng cho câu hỏi dạng liệt kê.
* **Số box tối đa** 100, NMS IoU 0.50 trên MCU, `CONF_THRESH 0.20f` trước NMS.
* **Ảnh vào**: camera RGB565 → RGB888 320×240, không resize thêm trên board.
* **Intent**: cửa sổ 32 token, vocab 261 (đúng thứ tự trong `main/models/vocab.cc`),
  khoảng trắng/không dấu, chuẩn hoá giống lúc train.
