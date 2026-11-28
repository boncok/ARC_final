# Tái lập end-to-end (từ dữ liệu đến firmware trên board)

Tất cả lệnh chạy **trong thư mục gốc** `FINAL_SUBMISSION/`. Các script tự tính
đường dẫn từ vị trí file, không hard-code ổ đĩa.

## 0. Chuẩn bị môi trường

| Việc | Yêu cầu |
|---|---|
| Train detector | Python 3.12 + `torch` (CPU/XPU/CUDA) + `ultralytics 8.4.198` + `opencv-python` |
| Export ONNX→TFLite | Python riêng có `tensorflow 2.21` + `onnx2tf` + `onnxsim` + `onnx` |
| Intent | cùng venv TensorFlow |
| Firmware | ESP-IDF **v5.2** (`IDF_PATH`) + board ESP32-S3 N16R8 |

Hai venv riêng (khuyến nghị):

~~~powershell
# venv A: torch
python -m venv .venv-torch; .venv-torch\Scripts\activate
pip install torch ultralytics==8.4.198 opencv-python numpy pillow

# venv B: tensorflow
python -m venv .venv-tf; .venv-tf\Scripts\activate
pip install tensorflow==2.21 onnx onnxsim onnx2tf numpy pillow
~~~

Đặt biến cho các lệnh dưới đây:

~~~bash
export MAIN_PY=<python venv A>
export TF_PY=<python venv B>
export PY=$MAIN_PY
~~~

## 1. Dữ liệu

Bộ nộp **đã kèm toàn bộ ảnh** trong `01_dataset/` (không cần tải thêm). Kiểm tra:

~~~bash
ls 01_dataset/*/images | head
wc -l 01_dataset/train_da2.txt        # 21.399 dòng (17.399 ảnh unique)
~~~

Nếu muốn sinh lại từ đầu:

~~~bash
# ảnh tổng hợp nền web (synth2) -> 02_training/_work/synth2/320x240
# (bộ nộp chỉ kèm 1.500 ảnh negative làm nền; muốn y hệt bản gốc thì tải thêm
#  ảnh Commons bằng 02_training/detect/fetch_commons.py rồi thêm lại vào backgrounds())
$PY 02_training/detect/synth2.py
# ảnh tổng hợp nền in-domain đã inpaint box (synth3) -> 02_training/_work/synth3/320x240
$PY 02_training/detect/synth3.py
# dựng lại manifest 21.399 dòng
$PY 02_training/detect/build_da2_list.py
~~~

## 2. Intent (TextCNN -> INT8 -> .cc)

~~~bash
$TF_PY 02_training/intent/train_export_intent.py
# -> 02_training/intent/repro/{textcnn_int8.tflite, textcnn_model.cc, textcnn_model.h, metrics.json}
#    (ban dang nap firmware nam o 02_training/intent/, hash 9597811a..., khong bi ghi de)
~~~

Kết quả mong đợi: `acc val = 1.0`, 192.485 tham số, 206.504 B int8.

## 3. Detector: chuỗi 6 giai đoạn (QAT + KD)

~~~bash
# chạy từng giai đoạn
STAGE=1 bash 02_training/detect/run_chain.sh
...
STAGE=6 bash 02_training/detect/run_chain.sh
# hoặc chạy cả chuỗi (lâu, ~vài giờ trên GPU/XPU)
bash 02_training/detect/run_chain.sh
~~~

Hoặc chạy 1 giai đoạn với tham số tuỳ ý:

~~~bash
MODEL=02_training/models/chain/qat_sup_coco5_rec2.pt \
DATA=01_dataset/data_da2.yaml \
EPOCHS=8 LR0=0.002 BATCH=48 IMGSZ=320 SEED=779 \
NAME=q_da4 OUT=02_training/models/qat_da4_repro.pt \
bash 02_training/detect/train_detect.sh
~~~

Lịch sử siêu tham số của cả 8 lần train: `02_training/runs_args/<run>/args.yaml`.

> **Tái lập chính xác bản nộp**: dùng `02_training/models/chain/qat_sup_coco5_rec2.pt` làm `MODEL`,
> `01_dataset/data_da2.yaml`, 8 epoch, LR 0.002, batch 48, seed 779 (lệnh trên).
> Chạy lại toàn bộ chain (stage 1→6) cũng cho chất lượng tương đương, nhưng số liệu có thể
> lệch nhỏ do augmentation/mini-batch ngẫu nhiên.

## 4. Calib + lượng tử hoá INT8 + sinh .cc

~~~bash
# 4.1 bộ calib 250 ảnh in-domain (nếu chưa có)
PY=$TF_PY bash 02_training/quantize/make_calib.sh
# -> 02_training/quantize/calib/calib_250.npy  (250 x 240 x 320 x 3 float32, ~230 MB)

# 4.2 export ONNX -> TFLite int8 -> mảng C + config firmware
MAIN_PY=$MAIN_PY TF_PY=$TF_PY \
  bash 02_training/quantize/export_int8.sh 02_training/models/model_FINAL_detector_qat_da4.pt da4
# -> 02_training/models/model_int8_da4.tflite  (388.312 B)
# -> 02_training/_work/exp_da4/{det_model.cc, det_model.h, model_config.h}
~~~

## 5. Cài model vào firmware + build + nạp

~~~bash
# 5.1 copy model + đặt ngưỡng per-class (mặc định = bảng đã tune)
bash 02_training/quantize/install_to_firmware.sh da4
~~~

~~~powershell
#    - cần IDF_PATH trỏ tới thư mục esp-idf (chứa export.ps1):
#        powershell: $env:IDF_PATH='F:/tele/edge-ai-challenge-2026-lan-2/_env/esp-idf'
#    - nếu không đặt IDF_TOOLS_PATH, script tự tìm <thư mục cha của IDF_PATH>/espressif-tools
#    - script tự dùng python_env có sẵn của IDF nếu máy chưa có python trong PATH,
#      và tự đổi %TEMP% sang 03_firmware/.tmp (một số máy chặn ghi %TEMP%)
# 5.2 build (và tự copy binary vào 03_firmware/prebuilt)
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode build
# 5.3 nạp xuống board (board ESP32-S3 qua COM6)
powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode flash -Port COM6
# hoặc gộp: -Mode build-flash
~~~

Muốn nạp bản đã build sẵn (không cần ESP-IDF):

~~~bash
python -m esptool --chip esp32s3 -b 460800 --before default_reset --after hard_reset \
  write_flash --flash_mode dio --flash_size 8MB --flash_freq 80m \
  0x0 03_firmware/prebuilt/bootloader.bin \
  0x8000 03_firmware/prebuilt/partition-table.bin \
  0x10000 03_firmware/prebuilt/esp32s3_infer.bin
~~~

## 6. Đánh giá định lượng (đường firmware)

~~~bash
# 6.1 chạy model int8 trên 320 ảnh val in-domain
$TF_PY 02_training/quantize/eval_real.py int8 \
   --tflite 02_training/models/model_FINAL_da4_int8.tflite --tag da4 --split val320

# 6.2 tính mAP50 / count-exact theo đúng metric của BTC
$TF_PY 02_training/quantize/eval_real.py metric --split val320 \
   02_training/eval_out/real_da4_val320.npz
~~~

Kết quả đã đo: `mAP50=0.9521  mAP50-95=0.7737  count-exact=0.925  box P=0.972 R=0.935`.

Có thể đánh giá checkpoint FP32:

~~~bash
$MAIN_PY 02_training/quantize/eval_real.py torch \
   --ckpt 02_training/models/model_FINAL_detector_qat_da4.pt --tag fp32da4 --split val320
~~~

## 7. Đánh giá end-to-end trên board (ảnh thật)

1. Nạp firmware, reset board: board phát Wi-Fi **ESP32S3-INFER / 12345678**, địa chỉ 192.168.4.1.
2. Nối PC vào Wi-Fi đó rồi gửi ảnh + câu hỏi:

~~~bash
python 03_firmware/test_run.py --img anh_that.png --q "co bao nhieu coc"
# in ra: {"answer": "...", "ms_det": 2165, "ms_intent": 67, "dets": [...]}
~~~

Latency đo trên board (serial log): `SELFTEST intent 67 ms`, `SELFTEST det 2165 ms`
→ tổng ≪ 10 s/câu.

## 8. Kiểm tra toàn vẹn bộ nộp

~~~bash
sha256sum -c SHA256SUMS.txt | tail -3
~~~
