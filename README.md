# ARC_final

Lời giải **Edge AI Challenge 2026** — vòng chung kết: detector YOLO11-P2 siêu nhẹ + TextCNN intent, chạy hoàn toàn trên **ESP32-S3** (TFLite Micro INT8).

## Kết quả model nộp

| Hạng mục | Giá trị |
|---|---|
| Detector | 197.433 tham số · INT8 **388.312 B** · input **320×240** |
| Intent | 192.485 tham số · INT8 **206.504 B** · seq 32, vocab 261 |
| Tổng model | 389.918 tham số · **594.816 B** (< 1,5 MB) |
| Latency trên board | detect **2.165 ms** + intent **67 ms** |
| mAP50 (320 ảnh val sạch) | **0,9521** · mAP50-95 0,7737 · count-exact 0,925 |

## Cấu trúc

```
FINAL_SUBMISSION/
├─ 00_docs/          # 5 tài liệu: tổng quan, khai báo pretrained, tái lập, tuân thủ kỹ thuật, kết quả
├─ 01_dataset/       # README + manifest + config YAML (ảnh: xem LARGE_FILES_OMITTED.txt)
├─ 02_training/      # detect/ intent/ quantize/ models/ runs_args/ eval_out/
├─ 03_firmware/      # esp32s3_infer/ (ESP-IDF project) + prebuilt/*.bin
└─ SHA256SUMS.txt
```

Bắt đầu đọc ở [FINAL_SUBMISSION/00_docs/README.md](FINAL_SUBMISSION/00_docs/README.md), sau đó
[02_TAI_LAP_END_TO_END.md](FINAL_SUBMISSION/00_docs/02_TAI_LAP_END_TO_END.md) để dựng lại từ đầu.

## Firmware

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File FINAL_SUBMISSION/03_firmware/build_and_flash.ps1 -Mode build-flash -Port COM6
```

Board phát AP `ESP32S3-INFER` (192.168.4.1); client test: `python FINAL_SUBMISSION/03_firmware/test_run.py --img anh.png --q "co bao nhieu coc"`.

## Ghi chú về dữ liệu lớn

Ảnh dataset (843 MB), checkpoint trung gian, COCO zip và build output **không** đưa lên Git.
Danh sách đầy đủ + hướng dẫn sinh lại: `LARGE_FILES_OMITTED.txt`.

---

# ARC_final
