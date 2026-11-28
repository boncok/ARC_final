# Edge AI Challenge 2026 - Vòng Chung Kết: hồ sơ mô hình + firmware

Thư mục này là **bộ nộp đầy đủ, chạy end-to-end và tái lập được** cho bài toán:

* **Detect**: đếm / khoanh vùng 7 lớp vật thể (**bottle, cup, phone, book, mouse, box, toy_car**) trên ảnh 320×240 do camera ESP32-S3 chụp.
* **Intent**: phân loại ý định câu hỏi tiếng Việt (không dấu) và trả lời (COUNT / EXIST / LOCATION / LIST / NONE).

Cả hai mô hình chạy **hoàn toàn on-device** trên ESP32-S3 (N16R8), không gọi mạng ngoài.

---

## 1. Mô hình đã chọn (bản dùng để thi đấu)

| Hạng mục | Giá trị |
|---|---|
| Detector | **qat_da4** = YOLO-lite (7 lớp, ReLU6, QAT) fine-tune trên bộ hỗn hợp 21.399 ảnh |
| Tham số detector | **197.433** (giới hạn 200.000) |
| Kích thước detector INT8 | **388.312 B** ≈ 0,37 MB |
| Intent | TextCNN (seq_len 32, E 96, C 192, vocab 261) |
| Tham số intent | **192.485** (giới hạn 200.000) |
| Kích thước intent INT8 | **206.504 B** ≈ 0,20 MB |
| Tổng INT8 | **594.816 B** ≈ 0,57 MB (giới hạn 1,5 MB) |
| Input | **320×240 RGB888** (giới hạn ≤ 320×240) |
| Ensemble / TTA | **Không** (một forward duy nhất cho mỗi model) |
| Latency on-device | det **2.165 ms**, intent **67 ms** (giới hạn 10 s/câu) |
| Firmware | `03_firmware/prebuilt/esp32s3_infer.bin` (1.632.416 B, sha256 `ea1fb70056fce86d…`), build từ source trong bộ nộp, đã nạp và boot trên board |

Ngưỡng per-class dùng trong firmware (tuned trên 320 ảnh val, nằm trong `main/logic.c`):

~~~
const float ANSWER_THR_CLASS[NUM_CLASSES] = {0.450f, 0.412f, 0.663f, 0.638f, 0.600f, 0.688f, 0.587f};
~~~

## 2. Kết quả đo (đường firmware: TFLite INT8 + decode DFL trên MCU)

| Model | val320 mAP50 | val320 count-exact | web mAP50 | web count | synth3 mAP50 |
|---|---|---|---|---|---|
| qat_sup (bản trước) | 0.9326 | 0.946 | 0.1349 | ~0.79 | – |
| coco5r2 | 0.9321 | 0.906 | 0.3063 | 0.832 | – |
| qat_da2 | 0.9389 | 0.920 | 0.1049 | 0.807 | – |
| qat_da3 | 0.9473 | 0.925 | 0.2259 | 0.839 | 0.6326 |
| **qat_da4 (nộp)** | **0.9521** | **0.925** | **0.2728** | **0.863** | 0.5985 |

* `val320` = 320 ảnh in-domain giữ riêng (không dùng để train): mAP50 **0.9521**, box P 0.972 / R 0.935, count-exact 0.925 (MAE 0.078).
* `web` = ảnh thật ngoài miền: mAP50 0.2728, gấp ~2× bản trước.
* `synth3` = ảnh tổng hợp nền in-domain có vật dán: mAP50 0.5985.

Số liệu **tái lập được** bằng lệnh ở mục 5 (đã chạy lại với đúng model trong `02_training/models/`).

## 3. Cấu trúc thư mục

~~~
FINAL_SUBMISSION/
├── 00_docs/            hồ sơ: README, khai báo pretrained, tái lập, tuân thủ, kết quả
├── 01_dataset/         TOÀN BỘ dữ liệu huấn luyện (17.399 ảnh + 320 val + intent CSV)
│   ├── ds_local/       dữ liệu BTC cấp (phân hoạch lại)        5.680 ảnh
│   ├── ds_all/         phần còn lại của dữ liệu BTC              320 ảnh
│   ├── synth2/         ảnh tổng hợp nền web                    3.000 ảnh
│   ├── synth3/         ảnh tổng hợp nền in-domain (inpaint)    4.000 ảnh
│   ├── coco/           COCO train2017, 5 lớp                   2.500 ảnh
│   ├── web/            ảnh thật (Wikimedia + ảnh lỗi của nhóm) 1.899 ảnh (399 pos + 1.500 neg)
│   ├── val_vc/         320 ảnh val in-domain (có nhãn + val_clean.txt)
│   ├── intent/         intent_train.csv, intent_test.csv, classes.txt, sample_submission.csv
│   ├── train_da2.txt   manifest huấn luyện 21.399 dòng (synth3 lặp ×2)
│   └── data_da2.yaml, data_ds_local.yaml, classes.txt
├── 02_training/        code huấn luyện + lượng tử hoá + model
│   ├── detect/         train QAT+KD, sinh dữ liệu tổng hợp, soup, wrapper
│   ├── intent/         train TextCNN -> tflite -> .cc
│   ├── quantize/       export ONNX -> TFLite INT8 -> .cc + config firmware
│   ├── models/         model cuối (.pt, .tflite, .cc) + teacher + chain 5 ckpt
│   ├── runs_args/      args.yaml + results.csv của cả 8 lần train
│   └── eval_out/       kết quả eval mẫu (npz) của model nộp
└── 03_firmware/        toàn bộ mã nguồn firmware + binary đã build
    ├── esp32s3_infer/  project ESP-IDF (main/, managed_components/, sdkconfig)
    ├── prebuilt/       esp32s3_infer.bin, bootloader.bin, partition-table.bin
    ├── build_and_flash.ps1
    └── test_run.py     client POST /run để test qua Wi-Fi
~~~

## 4. Quy trình huấn luyện (tóm tắt)

1. **Khởi tạo** detector từ `02_training/detect/relu6_init.pt` (kiến trúc `yolo11_p2_liteC.yaml`: P2 head, ReLU6 thay SiLU, 197.433 tham số).
2. **Chain 6 giai đoạn** (QAT + KD từ teacher YOLO11m-COCO): `run_chain.sh` stage 1→6. Giai đoạn cuối: `qat_sup_coco5_rec2.pt` → fine-tune 8 epoch trên `01_dataset/data_da2.yaml` (21.399 mẫu, LR 0.002, seed 779) → **qat_da4**.
3. **Lượng tử hoá INT8**: export ONNX dạng RAW-DPL (đồ thị dừng ở xác suất lớp + logits DFL 4×16), ONNX→TFLite full-int8 với 250 ảnh calib in-domain → `model_int8_da4.tflite` (388.312 B) → `.cc`.
4. **Intent**: train TextCNN trên `intent_train.csv` → `.tflite` INT8 (206.504 B) → `.cc`.
5. **Firmware**: chép `det_model.cc/.h` + `model_config.h` vào project, ghi ngưỡng per-class vào `logic.c`, build bằng ESP-IDF v5.2, nạp qua `idf.py flash`.

Chi tiết từng lệnh: `00_docs/02_TAI_LAP_END_TO_END.md`.

## 5. Kiểm tra nhanh (đã chạy đúng trong thư mục này)

~~~bash
cd FINAL_SUBMISSION
# đánh giá model int8 trên 320 ảnh val (python có tensorflow)
python 02_training/quantize/eval_real.py int8 --tflite 02_training/models/model_FINAL_da4_int8.tflite --tag check --split val320
python 02_training/quantize/eval_real.py metric --split val320 02_training/eval_out/real_check_val320.npz
# => mAP50=0.9521  count-exact=0.925  box P=0.972 R=0.935
~~~

Test end-to-end qua Wi-Fi (board phát AP `ESP32S3-INFER`, pass `12345678`, board ở 192.168.4.1):

~~~bash
python 03_firmware/test_run.py --img anh.png --q "co bao nhieu coc"
# => {"answer": ..., "ms_det": ..., "ms_intent": ...}
~~~

## 6. Tuân thủ quy định kỹ thuật

Bảng đối chiếu đầy đủ: `00_docs/03_TUAN_THU_KY_THUAT.md`.
Khai báo mô hình pretrained + dữ liệu ngoài: `00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md`.

## 7. Ghi chú môi trường (đã dùng khi huấn luyện)

* `ultralytics 8.4.198`, `torch 2.9.1+xpu` (Intel XPU), `tensorflow 2.21.0`, `onnx2tf`.
* Windows 11 + ESP-IDF v5.2 (Python 3.12), board ESP32-S3 N16R8 (16 MB flash / 8 MB PSRAM).
* Trên Windows, `ultralytics` cache nhãn bằng `ThreadPool` + `multiprocessing.Pipe`; trong sandbox chặt sẽ lỗi `PermissionError: [WinError 5]`. `02_training/detect/run_da2_wrap.py` và `prep_da2_cache.py` thay bằng `ThreadPoolExecutor` để chạy được.
