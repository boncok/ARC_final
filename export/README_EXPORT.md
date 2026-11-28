# Export pipeline — YOLO11-P2 + DetectLite → TFLite full-integer → firmware ESP32-S3

Pipeline xuất model phát hiện vật thể (P2–P4, head DetectLite, DFL 16 bins) sang
**TFLite full-integer**, sinh C array + overlay firmware cho repo baseline
[clbpioneer/edge-ai-challenge-2026-baseline](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline).

Có 2 artifact nạp được firmware (cùng graph, cùng overlay, chỉ khác kiểu số):

| artifact | kích thước | mAP50 (120 ảnh val sạch) | ms/ảnh x86 CPU | khi nào dùng |
|---|---|---|---|---|
| **export/out/model_int16.tflite** | **530 032 B (0.530 MB)** | **0.9710** (FP32 0.9728 → delta **−0.0018**) | 121.7 | **KHUYẾN NGHỊ** — gần như không mất độ chính xác |
| export/out/model_int8_qat.tflite | 452 352 B (0.452 MB) | 0.7919 (delta −0.1809) | 17.2 | chỉ khi cần tốc độ/arena nhỏ và chấp nhận mất mAP |

int16 = *int16 activations + int8 weights* (TFLite OpsSet EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8),
vẫn là full-integer, file chỉ 0.53 MB. Xem §4b để biết vì sao int8 thuần không đạt.

Mọi thứ ở đây **chỉ đọc** work/ của người khác; mọi file mới nằm trong export/.

---

## 1. Chạy lại (một lệnh)

    cd F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
    bash export/run_export.sh                       # mặc định work/soups/soup_v18.pt, 250 ảnh calib
    bash export/run_export.sh path/to/best.pt 300   # đổi weights / số ảnh calib

Lưu ý: run_export.sh là pipeline **PTQ int8** (ra model_int8.tflite, mAP50 0.7224). Artifact đang
ship là **int16 + QAT** — xem mục 1b ngay dưới (4 lệnh).

Chặng A chạy trong venv torch (có xpu_patch), chặng B trong venv TF:

| biến | giá trị |
|---|---|
| python chặng A | F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe (torch 2.9.1+xpu, ultralytics 8.4.198) |
| python chặng B | F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe (TF 2.21.0, onnx 1.20.1, onnx2tf 2.6.9, onnxsim 0.6.5, onnxruntime 1.26.0, numpy 2.2.6, ai-edge-litert 2.1.2) |
| env bắt buộc chặng A | PYTHONPATH=<root>/work/pysandbox, MPLCONFIGDIR=<root>/work/mpl, YOLO_CONFIG_DIR=<root>/work/ultralytics, sys.path += solution/lib, work |
| env chặng B | LAN2_DATA=<...>/egde-ai-challenge-2026-lan-2-qualifiers (cho 04_eval_q.py) |

Tạo venv TF nếu chưa có (đã làm, ghi lại để tái lập):

    F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe -m venv F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv
    F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe -m pip install \
      tensorflow onnx onnxruntime onnx2tf onnxsim opencv-python-headless pillow pyyaml
    # -> tensorflow 2.21.0, keras 3.15.1, tf_keras 2.21.0, onnx 1.20.1, onnxruntime 1.26.0,
    #    onnx2tf 2.6.9, onnxsim 0.6.5, numpy 2.2.6, protobuf 7.35.1, pillow 13.0.0

### Các bước (run_export.sh gọi tuần tự)

| bước | script | làm gì |
|---|---|---|
| A | export/export_onnx.py --weights … --outdir export/out | wrap model + **export head** bằng torch, xuất model.onnx (opset 13, input images 1x3x240x320 float RGB 0..1), export_meta.json, ref_torch.npz |
| A2 | export/make_calib.py --n 250 | 250 ảnh work/ds_local/images/train (shuffle seed 0) → export/out/calib_250.npy float32 [250,240,320,3] 0..1 (230 MB, **file tạm, sinh lại được**) |
| A3 | export/simplify_onnx.py (onnxsim) | model.onnx → model_sim.onnx (1022 → 598 node; bản F.pad cũ: 846 → 494). **Bắt buộc**: Pad động của ONNX làm onnx2tf hiểu sai (conv1 nhận 19 channel) |
| A4 | main-venv export/eval_fp32.py --limit 120 | mAP50 FP32 torch trên 120 ảnh val sạch → pred_fp32_torch.npz, metrics_fp32_torch.json |
| B | onnx2tf (-tb tf_converter) | model_sim.onnx → TF SavedModel export/_tmp/o2t/ |
| B1 | export/convert_tflite.py | SavedModel + calib_250.npy → model_int8.tflite (int8 full-integer, per-channel weight), model_float32.tflite, tflite_io_meta.json |
| B2 | export/eval_tflite.py | int8 vs ONNX FP32 trên 120 ảnh → verify_int8.json, model_info.json, op list thật |
| B3 | export/gen_c_array.py | out/det_model.cc/.h (alignas(16), 16 byte/dòng) + copy vào firmware_overlay/models/ |
| B4 | export/gen_firmware.py | firmware_overlay/model_config.h (RESOLVER_SIZE + REGISTER_OPS từ op thật, DET_ARENA_KB từ arena estimate), det_model.h, model_ops.txt, firmware_meta.json |
| C | export/host_decode_test/verify.py | biên dịch logic.c bằng gcc host, chạy decode_levels() trên tensor thật, so mAP với eval Python → out/verify_firmware.json |

### 1b. Đường đi của artifact đang ship (QAT → int16)

    ROOT=F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
    MAIN=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe     # torch
    TF=F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe     # tensorflow
    export PYTHONPATH=$ROOT/work/pysandbox MPLCONFIGDIR=$ROOT/work/mpl YOLO_CONFIG_DIR=$ROOT/work/ultralytics
    export LAN2_DATA=F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers

    # 1) QAT distillation (CPU 4 thread, ~14 phút cho 1200 ảnh / 10 epoch)
    $MAIN export/qat/qat_distill.py --weights work/soups/soup_v18.pt --out export/qat/qat_best.pt \
          --n-train 1200 --n-val 120 --n-calib 250 --epochs 10 --batch 16 --lr 1e-4 --threads 4

    # 2) export int8 + int16 + eval (dfl2d = softmax DFL dạng 2-D để int16 chạy được)
    bash export/qat/trial2d.sh export/qat/qat_best.pt qat2dv2
    #    -> export/out/model_int8_qat2dv2.tflite, model_int16_qat2dv2.tflite,
    #       export/_exp/qat2dv2/{verify_int8.json, int16/verify_int8.json}

    # 3) đóng gói C array + overlay cho bản int16
    cp export/out/model_int16_qat2dv2.tflite export/out/model_int16.tflite
    $TF export/gen_c_array.py --tflite export/out/model_int16.tflite --outdir export/out \
        --also export/firmware_overlay/models --symbol det_model --hname det_model.h --ccname det_model.cc
    $TF export/gen_firmware.py --tflite export/out/model_int16.tflite --outdir export/firmware_overlay \
        --dtype int16 --hname model_config.h --symbol det_model --hfile det_model.h
    #    (bản int8: gen_c_array --symbol det_model_int8 --hname det_model_int8.h --ccname det_model_int8.cc
    #     + gen_firmware --dtype int8 --hname model_config_int8.h --symbol det_model_int8 --hfile det_model_int8.h)

    # 4) kiểm chứng decode C trên tensor int16 + (tuỳ chọn) soát cú pháp
    $TF export/host_decode_test/verify.py --tflite export/out/model_int16.tflite \
        --levels export/_tmp/levels16.bin --ref export/out/verify_int16.json \
        --out export/out/verify_firmware_int16.json --build

Lưu ý: dump_levels trong verify.py **dequant hoá đúng như firmware** (int8/int16) nên so sánh được
trực tiếp mAP của đường decode C với eval Python.

### Bẫy đã gặp (ghi lại để khỏi mất thời gian)

1. **onnx2tf mặc định (flatbuffer_direct) không xuất SavedModel** và **crash** (0xC0000005) khi quantize int8. Phải dùng -tb tf_converter + tf_keras.
2. **Pad động**: nếu đưa model.onnx gốc vào onnx2tf, conv1 nhận [1,242,322,19] → lỗi Depth of input (19) is not a multiple ... Phải qua onnxsim để Pad thành hằng [0,0,8,0,0,0,8,0] = 8 dòng trên + 8 dòng dưới.
3. onnx2tf gọi onnxsim nội bộ bằng subprocess → FileNotFoundError [WinError 2] trên Windows (bỏ qua, nên tự chạy onnxsim).
4. F.pad trong graph → PADV2 với paddings 4-D: chạy được nhưng chặn đường int16 và QuantizationDebugger. Export head dùng torch.cat với buffer hằng → TFLite chỉ còn PAD chuẩn.
5. Interpreter._get_ops_details() mặc định kèm **XNNPACK DELEGATE** (rác) → phải tạo interpreter với BUILTIN_WITHOUT_DEFAULT_DELEGATES hoặc đọc flatbuffer.
6. get_output_details() **không** theo thứ tự mức: thực tế là (1,32,40,12), (1,64,80,12), (1,16,20,12). Mọi script sort theo -shape[1]; firmware đọc dims từng tensor nên không phụ thuộc thứ tự.
7. gcc gọi từ python trong venv TF không ghi được %TEMP% → build trong run_export.sh bằng bash, verify.py dùng lại exe (hoặc --build).
8. Ảnh val là 320x240; model **không chạy được ở 240x320** (240/32 floor = 7 ≠ 8 → lỗi shape). Letterbox của ultralytics pad thành 256x320; export head **bake sẵn** 8 dòng xám 114/255 trên + dưới, nên firmware vẫn nhận đúng ảnh 320x240.

---

## 2. Export head (bake decode vào graph)

export/export_onnx.py::ExportHead — **không sửa weights**, chỉ bọc model:

    input  images      float32 1x3x240x320, RGB [0,1]
      cat([pad_const(1x3x8x320, 114/255), x, pad_const])            -> 1x3x256x320
      backbone+neck (30 layer, C2PSA)                                -> P3/P4/P5 (stride 8/16/32)
      per level i (stride 4/8/16):
        box = head.cv2[i](f)  (4*reg_max=64 ch)                     # DFL logits
        cls = head.cv3[i](f)  (nc=7 ch)
        dist = (softmax(box.view(4,16)).mul(arange(16))).sum(-1)     # 4 khoảng cách (ô)
        cx = (gx+0.5 + (right-left)/2) * stride / 320
        cy = ((gy+0.5 + (bottom-top)/2) * stride - 8) / 240          # trừ pad
        w  = (left+right) * stride / 320 ,  h = (top+bottom) * stride / 240
        p_obj = max_c sigmoid(cls)                                    # = score của ultralytics
        out = cat([p_obj, cx, cy, w, h, sigmoid(cls)], -1)            # 12 kênh, NHWC
    outputs  p0 1x64x80x12, p1 1x32x40x12, p2 1x16x20x12              (float32)

DetectLite **không có nhánh objectness**: Detect.forward trả (dbox, cls.sigmoid()),
score = max_c sigmoid(cls_c). Vì vậy **ch0 = p_obj là xác suất cuối cùng**, firmware
**không nhân thêm** gì; class = argmax(ch5..11).

Chọn **xác suất** (không phải logits) cho cả 12 kênh để firmware không phải sigmoid/softmax,
và để decode_levels() khớp 1-1 với tflite_common.decode_outputs() của eval.

## 3. Model nạp firmware — thông số thật

### 3a. model_int16.tflite — artifact khuyến nghị

| | |
|---|---|
| file | export/out/model_int16.tflite — **530 032 byte (0.530 MB)**, luật cuộc thi ≤ 1.5 MB ✅ |
| params | 196 749 (trước fuse) / **194 021** (sau fuse BN), không đổi |
| scheme | **int16 activations + int8 weights**, per-channel weight, per-tensor activation, 250 ảnh calib, QAT distillation (export/qat/) |
| input | serving_default_images:0 1x240x320x3 **int16**, scale 3.0518509e−05 = 1/32768, zp 0 → int16 = (pixel/255)·32768 − 16384 (LUT trong infer.cc) |
| output int16 (zp 0) | p0 1x64x80x12 scale 6.5367589e−05 · p1 1x32x40x12 scale 1.1335280e−04 · p2 1x16x20x12 scale 1.5761606e−04 |
| ops | 628 op / **18 loại** (xem §5) |
| arena | peak 2 949 120 B (op #4, conv1 240x320x16 int16) + metadata 103 040 B + 10% = **3 357 376 B → DET_ARENA_KB 3584** |
| weights (const buffer) | 257 590 B |

### 3b. model_int8_qat.tflite — bản nhẹ (nếu cần tốc độ)

| | |
|---|---|
| file | export/out/model_int8_qat.tflite — 452 352 byte (0.452 MB) |
| input | serving_default_images:0 1x240x320x3 **int8**, scale 1/255, zp −128 → int8 = pixel − 128 (LUT y như baseline) |
| output int8 | p0 1x64x80x12 · p1 1x32x40x12 · p2 1x16x20x12 (scale/zp per-tensor, đọc từ tensor lúc init, không hard-code) |
| ops | 586 op / **18 loại** |
| arena | peak 1 474 560 B + metadata 98 448 B + 10% = **1 730 308 B → DET_ARENA_KB 2048** |
| khi nào | chỉ khi ưu tiên tốc độ: 17.2 ms/ảnh so với 121.7 ms của int16 (kernel int16 của TFLite là reference, không SIMD/esp-nn) |

Cả hai dùng **cùng** overlay firmware: infer.cc tự phát hiện kiểu tensor (int8/int16) lúc init
và chọn LUT tương ứng — chỉ cần đổi det_model.cc + model_config.h.

## 4. Chất lượng (120 ảnh val_clean.txt, CPU, không đụng GPU)

### 4a. Bảng tổng (mọi biến thể, cùng protocol)

| biến thể | file | size (B) | mAP50 | mAP50-95 | delta mAP50 vs FP32 | ms/ảnh CPU |
|---|---|---|---|---|---|---|
| torch FP32 (tham chiếu) | soup_v18.pt | — | 0.9728 | 0.8622 | 0 | 39.7 |
| ONNX FP32 (export head) | model_sim.onnx | 983 785 | 0.9728 | 0.8622 | +0.0000 | 10.9 |
| **TFLite int16 act + int8 w (QAT)** | **model_int16.tflite** | **530 032** | **0.9710** | **0.8607** | **−0.0018** ✅ | 121.7 |
| TFLite int8 PTQ (bản gốc, không QAT) | model_int8.tflite | 449 992 | 0.7224 | 0.3725 | −0.2504 | 17.0 |
| TFLite int8 PTQ, calib 500 ảnh | — | 449 992 | 0.7043 | 0.3688 | −0.2685 | 17.0 |
| TFLite int8, QAT (5-D softmax) | — | 449 992 | 0.7919 | 0.4147 | −0.1809 | 17.2 |
| TFLite int8, QAT + DFL 2-D softmax | model_int8_qat.tflite | 452 352 | 0.7919 | 0.4147 | −0.1809 | 17.2 |

Mốc cần đạt của task là delta ≤ 0.005: **int16 đạt (−0.0018)**, int8 thuần **không đạt** kể cả khi
đã QAT. Trên board, firmware còn lọc theo CONF_THRESH riêng (§7), nên chọn CONF_THRESH 0.01f.

### 4b. Vì sao int8 thuần không đạt — chuỗi bằng chứng (đo thật)

* float32 TFLite == ONNX **chính xác** (0.9721/0.9721) → onnx2tf lower đúng, mất mát 100% do lượng tử hoá.
* Quét ngưỡng conf 0→0.25 không cứu được mAP int8 (0.688–0.722) → không phải lỗi threshold.
* int8 sinh ~3× số box và box bị phình/lệch (IoU 0.59–0.90) → mAP50-95 sụp mạnh.
* So từng tầng (experimental_preserve_all_tensors): ngay output **CONV_2D đầu tiên** dải [−121, 94],
  step int8 ≈ 0.85, rel error tăng dần tới 0.35–0.5 ở head → **per-tensor activation range** là nút cổ chai.
* Sai số theo kênh output (int8 vs float32, 20 ảnh): obj ~3e-4, cls ~1e-4, nhưng **w/h** 0.016–0.05
  (5–16 px) → lỗi tập trung ở nhánh box/DFL.
* Thử **clamp** box logits [−6,10]/[−12,24], cls [−12,4], SiLU [−12,47]: đều **tệ hơn** (0.6431–0.6765),
  dù FP32 vẫn 0.9711. Thử **calib 500 ảnh**: tệ hơn (0.7043). Thử **experimental_new_quantizer**:
  file giống hệt từng byte (TF 2.21 đã mặc định MLIR quantizer).
* **QAT distillation** (export/qat/qat_distill.py: fake-quant per-tensor asymmetric int8 cho input/output
  activation + per-channel symmetric cho weight, distill theo 3 tensor output của export head, 1200 ảnh,
  10 epoch, 13.8 phút CPU) chỉ kéo int8 từ 0.7224 → **0.7919**. Mô phỏng torch cùng kiểu quantize cho
  0.9686 (không tái tạo được mức 0.79) → phần mất thêm nằm ở các tensor **không phải conv**
  (ADD/CONCAT/MUL/LOGISTIC) và số học int8 của nhánh DFL.
* Đổi DFL softmax sang **2-D** (reshape [−1,16]) để mở đường int16: int8 **không đổi** (0.7919) →
  5-D softmax không phải nguyên nhân; nhưng nhờ vậy **int16 chạy được** và đạt 0.9710.
* Kết luận: với 194k params, per-tensor int8 activation không đủ; **int16 activation (weights vẫn int8)**
  là mức thấp nhất còn giữ được độ chính xác. QAT là điều kiện cần để int16 đạt mức này (int16 + weights
  PTQ chưa thử vì QAT đã đủ).

## 5. Op TFLite thật + đối chiếu esp-tflite-micro

Đọc từ flatbuffer (Interpreter với experimental_op_resolver_type=BUILTIN_WITHOUT_DEFAULT_DELEGATES
+ parse schema_py_generated), model_int16 có **628 op / 18 loại**:

| op | số lần | có trong esp-tflite-micro | resolver |
|---|---|---|---|
| MUL | 136 | ✅ | AddMul |
| LOGISTIC | 104 | ✅ | AddLogistic |
| CONV_2D | 101 | ✅ | AddConv2D |
| TRANSPOSE | 64 | ✅ | AddTranspose |
| QUANTIZE | 47 | ✅ | AddQuantize |
| STRIDED_SLICE | 38 | ✅ | AddStridedSlice |
| ADD | 38 | ✅ | AddAdd |
| RESHAPE | 27 | ✅ | AddReshape |
| CONCATENATION | 22 | ✅ | AddConcatenation |
| DEPTHWISE_CONV_2D | 14 | ✅ | AddDepthwiseConv2D |
| SUB | 9 | ✅ | AddSub |
| PAD | 7 | ✅ | AddPad |
| SOFTMAX | 5 | ✅ | AddSoftmax |
| BATCH_MATMUL | 4 | ✅ | AddBatchMatMul |
| MAX_POOL_2D | 3 | ✅ | AddMaxPool2D |
| RESIZE_NEAREST_NEIGHBOR | 3 | ✅ | AddResizeNearestNeighbor |
| SUM | 3 | ✅ | AddSum |
| REDUCE_MAX | 3 | ✅ | AddReduceMax |

**Không có op nào ngoài danh sách esp-tflite-micro hỗ trợ** (tflm_unsupported: [] trong
verify_int16.json). Không có fused activation (RELU…) nên không phải đăng ký thêm op activation.
RESOLVER_SIZE = **18**, REGISTER_OPS đăng ký đúng 18 op trên (baseline 12).

model_int8_qat.tflite dùng **cùng 18 loại op**, chỉ khác số lượng: 586 op (QUANTIZE 5 thay vì 47,
RESHAPE 21 thay vì 24, TRANSPOSE 64 thay vì 58) → cùng overlay, không phải sửa model_config.h.

Cảnh báo còn lại (không phải op thiếu):

* PAD + QUANTIZE + TRANSPOSE/BATCH_MATMUL/SUM chiếm ~150 op "phụ" — chúng đến từ DFL và từ việc
  onnx2tf lower torch.cat/softmax; chạy được nhưng tốn thời gian. Muốn nhanh hơn thì thay DFL bằng
  conv 1x1 + argmax mềm ngay trong export head (không làm ở đây vì đã đạt mAP và file nhỏ).
* Arena **3.5 MB PSRAM** cho int16 (int8: 2 MB): ESP32-S3 N16R8 có 8 MB PSRAM → thoải mái; board chỉ
  2 MB thì dùng bản int8 (mAP thấp hơn) hoặc phải kiểm tra lại. Lúc boot xem log
  "arena dung … / 3584 KB" để chắc chắn.
* Kernel **int16 của TFLite là reference implementation**, không có SIMD/esp-nn → trên x86 chậm
  ~7× int8 (121.7 vs 17.2 ms/ảnh). Trên ESP32-S3 chưa đo; nếu tốc độ là yêu cầu cứng thì phải
  chọn int8 (0.7919) hoặc QAT thêm cho int8.

## 6. Firmware overlay (export/firmware_overlay/)

| file | thay đổi |
|---|---|
| model_config.h | **SINH TỰ ĐỘNG** (gen_firmware.py --dtype int16): RESOLVER_SIZE 18 + REGISTER_OPS theo op thật, DET_ARENA_KB **3584**, DET_MAX_CAND **2048**, CONF_THRESH **0.01f**, DET_INPUT_H/W, DET_LEVELS 3, DET_MODEL_DATA det_model. Phần textcnn/vocab giữ nguyên. |
| model_config_int8.h | biến thể cho model_int8_qat.tflite: DET_ARENA_KB 2048, DET_MODEL_DATA det_model_int8 (cùng 18 op) |
| infer.h | **không đổi** (copy nguyên bản baseline, IMG_W 320, IMG_H 240, IMG_BYTES 230400) |
| infer.cc | **HỖ TRỢ CẢ int8 VÀ int16**: infer_init() phát hiện in->type (int8/int16) → chọn LUT tương ứng, kiểm tra 3 output NHWC …x12; cấp s_dec (float, PSRAM) + s_cand (**2048 det_t**, PSRAM); infer_detect() dequant từng output (int8 hoặc int16) → decode_levels(). |
| logic.h | thêm #define DET_CHANNELS (5 + NUM_CLASSES) và khai báo decode_levels(); **giữ** decode_grid() cũ |
| logic.c | thêm decode_levels() + helper sort_nms() (class-wise NMS giống decode_grid); phần text/intent giữ nguyên, decode_grid() cũ vẫn còn |
| models/det_model.cc/.h | **SINH TỰ ĐỘNG** từ model_int16.tflite: alignas(16), 16 byte/dòng, det_model_len = 530032 |
| det_model_int8.h + out/det_model_int8.cc | (tuỳ chọn) bản int8, symbol det_model_int8, det_model_int8_len = 452352 |
| _syntaxcheck/ | stub header ESP-IDF/TFLM **chỉ để gcc -fsyntax-only trên host**, không copy vào firmware |

decode_levels(): score = v[0] (**đã là xác suất**, không sigmoid), class = argmax(v[5..11]),
x1=cx−w/2 … clamp 0..1, sort giảm dần theo score, NMS class-wise. Tương đương chính xác
decode_outputs() của eval (đã chứng minh bằng test C ở mục 7).

### Cài overlay vào repo baseline

    # trong repo edge-ai-challenge-2026-baseline
    cp <export>/firmware_overlay/infer.cc        main/
    cp <export>/firmware_overlay/infer.h         main/
    cp <export>/firmware_overlay/logic.c         main/
    cp <export>/firmware_overlay/logic.h         main/
    cp <export>/firmware_overlay/model_config.h  main/
    cp <export>/firmware_overlay/models/det_model.cc main/models/
    cp <export>/firmware_overlay/models/det_model.h  main/models/
    # textcnn_model.cc/.h, vocab.cc/.h, index.html, cam.c, main.c, CMakeLists giữ nguyên
    idf.py set-target esp32s3 && idf.py build

Đổi sang bản int8 (nhẹ hơn, kém chính xác hơn):

    cp <export>/firmware_overlay/model_config_int8.h   main/model_config.h
    cp <export>/firmware_overlay/models/det_model_int8.h main/models/
    cp <export>/firmware_overlay/models/det_model_int8.cc main/models/   # symbol det_model_int8
    # thêm det_model_int8.cc vào MODEL_SRCS trong main/CMakeLists.txt

Cả hai bản dùng chung infer.cc/logic.c (infer.cc tự chọn LUT int8 hay int16 theo in->type),
nên chỉ cần đổi model_config.h + file C array.

## 7. Kiểm chứng decode của firmware (chạy thật bằng gcc host)

export/host_decode_test/verify.py → export/out/verify_firmware_int16.json (model_int16, tensor int16
dequant đúng như firmware làm, rồi decode bằng logic.c biên dịch gcc):

| cấu hình | conf / iou / max_cand | dets | mAP50 | mAP50-95 | so với eval Python |
|---|---|---|---|---|---|
| eval_parity | 0.0005 / 0.65 / 512 | 4125 | **0.9710** | 0.8606 | **−0.0000** (khớp tuyệt đối) |
| firmware_default (baseline) | 0.3 / 0.5 / 512 | 883 | 0.9463 | 0.8443 | −0.0247 |
| conf 0.05 / 512 | 0.05 / 0.5 / 512 | 1004 | 0.9602 | 0.8514 | −0.0108 |
| **firmware_tuned (đang dùng)** | **0.01 / 0.5 / 2048** | **1348** | **0.9689** | 0.8556 | **−0.0021** |
| conf 0.005 / 4096 | 0.005 / 0.5 / 4096 | 1638 | 0.9709 | 0.8564 | −0.0001 |
| no_cand_buffer_100 | 0.0005 / 0.65 / **100** | 2675 | 0.7125 | 0.6089 | −0.2585 ⚠️ |

Bài học: decode_levels() dừng khi đầy max **trước** NMS, nên nếu max = 100 thì NMS chỉ thấy 100 box
quét đầu tiên → mAP sụp. Vì vậy infer.cc giải mã vào buffer **2048** (DET_MAX_CAND) rồi mới cắt về
max của caller. Ngoài ra CONF_THRESH 0.3 của baseline làm mất 0.025 mAP → đặt 0.01f.

Bản int8 (verify_firmware.json) cũng khớp tuyệt đối với eval Python → decode không phụ thuộc kiểu số.

Biên dịch tĩnh đã kiểm (gcc 14.2.0 MSYS2): -std=c11 logic.c ✅, -x c++ -std=c++17 infer.cc ✅
(cả biến thể int16 và int8), models/det_model.cc ✅.

## 8. File sinh ra

    export/out/
      model_int16.tflite     530 032 B   <- NẠP VÀO FIRMWARE (khuyến nghị)
      model_int8_qat.tflite  452 352 B   <- phương án nhẹ/tốc độ (mAP50 0.7919)
      model_int8.tflite      449 992 B   <- bản PTQ gốc (mAP50 0.7224, chỉ để tham chiếu)
      model_float32.tflite   989 796 B   (tham chiếu, không dùng trên board)
      model.onnx / model_sim.onnx        (chặng B)
      det_model.cc/.h                    (C array int16, cũng copy sang firmware_overlay/models/)
      det_model_int8.cc/.h               (C array int8, symbol det_model_int8)
      verify_int16.json                  (mAP + ms + op + arena + IO quant của bản int16)
      verify_int8.json / verify_int8_qat.json  (bản int8 PTQ / QAT)
      verify_firmware_int16.json         (kiểm chứng decode C trên tensor int16)
      verify_firmware.json               (kiểm chứng decode C trên tensor float32)
      model_info.json, export_meta.json, tflite_io_meta.json, metrics_fp32_torch.json
      pred_fp32_torch.npz, pred_fp32_onnx.npz, pred_int8_tflite.npz, ref_torch.npz
      calib_250.npy        230 MB        <- file tạm, sinh lại bằng make_calib.py

    export/           export_onnx.py, simplify_onnx.py, make_calib.py, convert_tflite.py,
                      eval_fp32.py, eval_tflite.py, gen_c_array.py, gen_firmware.py,
                      tflite_arena.py, tflite_common.py, run_export.sh
    export/qat/       qat_distill.py (QAT distillation), qat_export.sh, trial2d.sh,
                      qat_best.pt, train.log, qat_log.json, qat_simeval.py
    export/host_decode_test/   test_logic.c, mk_levels.py, verify.py
    export/firmware_overlay/   infer.cc/h, logic.c/h, model_config.h (+ model_config_int8.h),
                      models/det_model.*, det_model_int8.h, PATCH_NOTES.md, _syntaxcheck/

## 9. Giới hạn đã biết

* **int8 thuần vẫn mất 0.18 mAP50** kể cả sau QAT; muốn int8 đạt phải QAT sâu hơn (nhiều epoch hơn,
  full train set, hoặc quantize cả các tensor không phải conv trong graph). Artifact khuyến nghị là
  **int16** (delta −0.0018 so với FP32).
* Tốc độ int16 trên ESP32-S3 **chưa đo** (kernel reference, chậm trên x86); cần benchmark trên board.
* Chưa build bằng ESP-IDF thật (không cài IDF trong môi trường này); đã kiểm bằng gcc -fsyntax-only
  + op list đọc từ flatbuffer + arena estimate. Lần build đầu trên board nên xem log
  "arena dung … / 3584 KB" và kết quả AllocateTensors để phát hiện op thiếu.
* Arena là **ước lượng phân tích** theo lifetime tensor (peak live + metadata + 10%), không phải
  arena_used_bytes() thật của TFLM; sai số vài % là bình thường.
* calib_250.npy 230 MB nằm trong export/out/ — chỉ để tiện chạy lại, có thể xoá.
* Chi tiết từng thay đổi so với firmware gốc: xem export/firmware_overlay/PATCH_NOTES.md.
