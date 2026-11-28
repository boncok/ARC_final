# ARC_final - Edge AI Challenge 2026 (vòng chung kết)

Lời giải chạy hoàn toàn trên **ESP32-S3**: detector YOLO11-P2 siêu nhẹ (QAT + KD) + TextCNN phân loại câu hỏi, cả hai ở dạng **INT8 / TFLite Micro**.

Repo này chỉ chứa thư mục **FINAL_SUBMISSION** (bộ nộp chính thức).

## Kết quả

| Hạng mục | Giá trị |
|---|---|
| Detector | 197.433 tham số · INT8 **388.312 B** · input **320×240** · mAP50 **0,9521** (320 ảnh val sạch) |
| Intent | 192.485 tham số · INT8 **206.504 B** · seq 32, vocab 261 · val accuracy 1,000 |
| Tổng | 389.918 tham số · **594.816 B** (< 1,5 MB) |
| Latency trên board | detect **2.165 ms** + intent **67 ms** (≪ 10 s/câu) |

## Cấu trúc

969696
FINAL_SUBMISSION/
├─ 00_docs/          README, khai báo pretrained, tái lập end-to-end, tuân thủ kỹ thuật, kết quả
├─ 01_dataset/       README, manifest train_da2.txt (21.399 dòng), data_da2.yaml, data_ds_local.yaml
├─ 02_training/      detect/ (QAT+KD, chain 6 giai đoạn, sinh dữ liệu synth2/synth3)
│                    intent/ (TextCNN -> TFLite INT8 -> .cc)
│                    quantize/ (ONNX RAW-DPL -> TFLite INT8 -> .cc + config firmware, eval, metric BTC)
│                    models/ (checkpoint FP16(FP32), tflite INT8, det_model.cc, teacher, chain/)
│                    eval_out/, runs_args/
├─ 03_firmware/      esp32s3_infer/ (project ESP-IDF v5.2 đầy đủ, kèm managed_components)
│                    prebuilt/ (esp32s3_infer.bin 1.632.416 B, bootloader, partition-table)
│                    build_and_flash.ps1, test_run.py
└─ SHA256SUMS.txt    sha256 của mọi file có trong repo (96sha256sum -c96 trong FINAL_SUBMISSION/)
969696

Bắt đầu đọc ở [00_docs/README.md](FINAL_SUBMISSION/00_docs/README.md).

## Chạy lại end-to-end

Xem [00_docs/02_TAI_LAP_END_TO_END.md](FINAL_SUBMISSION/00_docs/02_TAI_LAP_END_TO_END.md). Tóm tắt:

969696bash
cd FINAL_SUBMISSION
bash 02_training/detect/run_chain.sh            # 6 giai đoạn -> 02_training/models/qat_da4.pt
bash 02_training/quantize/make_calib.sh        # calib 250 ảnh
bash 02_training/quantize/export_int8.sh 02_training/models/qat_da4.pt da4
bash 02_training/quantize/install_to_firmware.sh da4
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode build-flash -Port COM6
969696

## Firmware

Board phát Wi-Fi **ESP32S3-INFER** (192.168.4.1). Test nhanh:

969696bash
python FINAL_SUBMISSION/03_firmware/test_run.py --img anh.png --q "co bao nhieu coc"
969696

Không cần ESP-IDF, có thể nạp thẳng binary đã build:

969696bash
python -m esptool --chip esp32s3 -b 460800 write_flash --flash_mode dio --flash_size 8MB \
  0x0 FINAL_SUBMISSION/03_firmware/prebuilt/bootloader.bin \
  0x8000 FINAL_SUBMISSION/03_firmware/prebuilt/partition-table.bin \
  0x10000 FINAL_SUBMISSION/03_firmware/prebuilt/esp32s3_infer.bin
969696

## Ghi chú về dữ liệu

Repo chứa **code + model + tài liệu + firmware**, không chứa ảnh dataset (766 MB) và các checkpoint trung gian.
Manifest đầy đủ ({9601_dataset/train_da2.txt96}) liệt kê tất cả ảnh đã dùng; nguồn của từng tập
(BTC cấp, COCO train2017, Wikimedia Commons, ảnh tự chụp, ảnh tổng hợp tự sinh) nằm trong
[00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md](FINAL_SUBMISSION/00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md).
