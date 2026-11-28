# 02_training - code huấn luyện, lượng tử hoá và model

~~~
detect/     train QAT + KD, sinh dữ liệu tổng hợp, chuỗi 6 giai đoạn
intent/     train TextCNN -> TFLite INT8 -> .cc
quantize/   export ONNX (RAW-DPL) -> TFLite INT8 -> .cc + config firmware
models/     model cuối + teacher + chain checkpoint trung gian
runs_args/  args.yaml + results.csv của 8 lần train
eval_out/   npz kết quả đánh giá
~~~

## detect/

| File | Vai trò |
|---|---|
| `train_qat_sup.py` | vòng train chính: QAT (fake-quant per-channel), KD từ teacher, ReLU6, assert ≤200k params |
| `run_da2_wrap.py` | wrapper: thay `ultralytics ThreadPool` bằng `ThreadPoolExecutor` (fix `WinError 5`) rồi chạy trainer |
| `prep_da2_cache.py` | dựng cache nhãn trước khi train (cùng lý do trên) |
| `train_detect.sh` | chạy 1 giai đoạn với biến môi trường MODEL/DATA/EPOCHS/LR0/SEED/OUT |
| `run_chain.sh` | chuỗi 6 giai đoạn đúng lịch sử train (`STAGE=1..6` hoặc chạy hết) |
| `synth2.py`, `synth3.py` | sinh ảnh tổng hợp (nền web / nền in-domain inpaint + vật crop) |
| `build_da2_list.py` | dựng manifest 21.399 dòng |
| `build_coco_ds.py`, `build_coco_train_ds.py`, `fetch_commons.py`, `build_web_ds.py` | tạo dataset COCO/web |
| `soup2.py` | trộn weight 2 checkpoint (phương án đã thử, không dùng cho bản nộp) |
| `relu6_init.pt`, `yolo11_p2_liteC.yaml` | khởi tạo kiến trúc detector (197.433 tham số) |
| `xpu_patch.py`, `thread_loader.py`, `lite_head.py`, `kd_v20.py`, `qat_sup.py` | module hỗ trợ (patch XPU, loader, head tối giản, KD, fake-quant) |

## intent/

`train_export_intent.py` → `textcnn_int8.tflite` + `textcnn_model.cc/.h` + `metrics.json`.
`textcnn_intent.py` là bản định nghĩa model tham chiếu.

## quantize/

| File | Vai trò |
|---|---|
| `export_onnx.py` | torch → ONNX dạng RAW-DPL (6 output: 3 mức × (cls probs, DFL 4×16)) |
| `simplify_onnx.py` | onnxsim |
| `convert_tflite.py` | ONNX → TFLite full-int8 (calib 250 ảnh) |
| `gen_c_array.py`, `gen_firmware.py` | sinh `.cc/.h` + `model_config.h` (arena, tensor arena, ops) |
| `make_calib.sh`, `make_calib.py` | tạo `calib_250.npy` từ 250 ảnh in-domain |
| `export_int8.sh` | chạy trọn pipeline A→B4 cho 1 checkpoint |
| `install_to_firmware.sh` | copy model vào `03_firmware` + ghi ngưỡng per-class vào `logic.c` |
| `eval_real.py`, `tune2.py`, `tune_tableD.py` | đánh giá + tune ngưỡng |
| `raw_decode.py`, `detlib.py`, `count_eval.py` | decode DFL/logits trên host (giống MCU) + metric đếm |
| `eval_official/` | script metric chính thức của BTC (`04_eval_q.py`); harness tái lập trong bộ nộp là `eval_real.py metric` (cùng công thức mAP, dùng chung `detlib.py`). Muốn chạy trực tiếp 04_eval_q.py thì đặt `EVAL_DS=01_dataset/val_vc` |

## models/

| File | Nội dung |
|---|---|
| `model_FINAL_detector_qat_da4.pt` | checkpoint detector nộp bài (FP32) |
| `model_FINAL_da4_int8.tflite` | detector INT8 đúng bản trong firmware (388.312 B) |
| `det_model.cc` | mảng C của detector |
| `teacher_q_m320_best.pt` | teacher YOLO11m-COCO đã chưng cất 7 lớp (dùng khi train) |
| `chain/*.pt` | 5 checkpoint trung gian của chain |

## Tái lập

Xem `00_docs/02_TAI_LAP_END_TO_END.md`.

## Ghi chú về `repro/`

`train_export_intent.py` ghi kết quả vào `intent/repro/` (không ghi đè bản đang nạp firmware).
Thư mục `intent/repro/` chứa kết quả **chạy lại** pipeline intent trong chính bộ nộp
(`textcnn_model.cc`, `textcnn_model.h`, `textcnn_int8.tflite`, `metrics.json`):
cùng số tham số (192.485), cùng dung lượng TFLite (206.504 B), cùng độ chính xác
(acc_keras = acc_int8 = 1.0) nhưng **trọng số khác** bản đang nộp vì quá trình train
có yếu tố ngẫu nhiên. Bản **được nạp vào firmware và dùng khi thi** là bản nằm ngay
trong `02_training/intent/` (hash 9597811a…, trùng khớp từng byte với
`03_firmware/esp32s3_infer/main/models/textcnn_model.cc`).
