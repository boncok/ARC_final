# 03_firmware - mã nguồn + binary firmware ESP32-S3

~~~
esp32s3_infer/   project ESP-IDF v5.2 (main/, models/, managed_components/, sdkconfig)
prebuilt/        esp32s3_infer.bin, bootloader.bin, partition-table.bin
build_and_flash.ps1
test_run.py      client gửi ảnh + câu hỏi qua HTTP để test end-to-end
~~~

## Luồng xử lý trên chip

1. Camera chụp 320×240 RGB888 (`main/cam.c`).
2. **Detector INT8** (`main/models/det_model.cc`) chạy 1 forward → xác suất 7 lớp + logits DFL.
3. `decode_raw` trong `main/logic.c`: DFL softmax/expectation + NMS (IoU 0.50) trên MCU.
4. **Intent TextCNN INT8** (`main/models/textcnn_model.cc`) phân loại câu hỏi → COUNT/EXIST/LOCATION/LIST/NONE.
5. `logic.c` soạn câu trả lời tiếng Việt dùng `ANSWER_THR_CLASS` (ngưỡng per-class).

## Cấu hình đang dùng

~~~c
// main/model_config.h (do gen_firmware.py sinh)
#define DET_ARENA_KB 1536
#define TXT_ARENA_KB 256
#define CONF_THRESH  0.20f
#define NMS_IOU      0.50f

// main/logic.c
const float ANSWER_THR_CLASS[NUM_CLASSES] = {0.450f, 0.412f, 0.663f, 0.638f, 0.600f, 0.688f, 0.587f};
#define LIST_THR 0.25f
~~~

## Binary có sẵn (prebuilt/)

| File | Bytes | SHA-256 |
|---|---|---|
| `esp32s3_infer.bin` | 1.632.416 | `ea1fb70056fce86dd4be6488d94dbcc77bcb2a99bd049339fb3cd178f6b034e0` |
| `bootloader.bin` | – | `8feeee13b6aa4d52b42d7d04191d4995dae01da523a43265c5bb66b2aa95b853` |
| `partition-table.bin` | – | `fd8026bff850ca0dee41c41305160317fffe604dda30a9bd5a701ac82d96fa17` |

`prebuilt/esp32s3_infer.bin` **chính là** bản đang chạy trên board (đã nạp qua COM6, boot log ở dưới). Build lại từ `esp32s3_infer/` cho ra binary **cùng dung lượng, cùng hành vi** nhưng hash có thể khác vì build của ESP-IDF không tái lập bit-exact (metadata thời điểm build).

## Build / nạp

~~~powershell
# build (và copy binary vào prebuilt/)
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode build
# nạp qua COM6
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode flash -Port COM6
# cả hai
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode build-flash -Port COM6
~~~

Cần ESP-IDF v5.2: đặt biến `IDF_PATH` (và `IDF_TOOLS_PATH` nếu dùng tool riêng).

Nạp nhanh không cần ESP-IDF:

~~~bash
python -m esptool --chip esp32s3 -b 460800 --before default_reset --after hard_reset \
  write_flash --flash_mode dio --flash_size 8MB --flash_freq 80m \
  0x0 prebuilt/bootloader.bin 0x8000 prebuilt/partition-table.bin 0x10000 prebuilt/esp32s3_infer.bin
~~~

## Test

Board phát Wi-Fi `ESP32S3-INFER` (pass `12345678`), địa chỉ `http://192.168.4.1`:

~~~bash
python test_run.py --img anh.png --q "co bao nhieu coc"
~~~

Serial log khi boot (đã đo trên board):

~~~
I (1304) main: SELFTEST intent 67 ms (idx 2)
I (3474) main: SELFTEST det 2165 ms (0 box)
I (3474) cam_hal: cam init ok
~~~
