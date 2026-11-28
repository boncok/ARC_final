# PATCH NOTES - overlay so voi repo baseline

Repo goc: https://github.com/clbpioneer/edge-ai-challenge-2026-baseline (main/)
Overlay:  export/firmware_overlay/

Overlay dang o trang thai **int16** (artifact khuyen nghi, xem export/README_EXPORT.md).
Ban int8 nhanh hon van duoc giu: model_config_int8.h + models/det_model_int8.{h,cc}.

## 0. Cai overlay

    cp export/firmware_overlay/infer.cc            <fw>/main/infer.cc
    cp export/firmware_overlay/infer.h             <fw>/main/infer.h            # khong doi
    cp export/firmware_overlay/logic.c             <fw>/main/logic.c
    cp export/firmware_overlay/logic.h             <fw>/main/logic.h
    cp export/firmware_overlay/model_config.h      <fw>/main/model_config.h     # int16
    cp export/firmware_overlay/models/det_model.cc <fw>/main/models/det_model.cc
    cp export/firmware_overlay/models/det_model.h  <fw>/main/models/det_model.h

    idf.py set-target esp32s3 && idf.py build && idf.py -p COMx flash monitor

Khong can sua main.c, cam.c, main/CMakeLists.txt (det_model.cc nam trong MODEL_SRCS
cua template, ten file/gia tri khong doi).

Doi sang ban int8 (khong can sua infer.cc - tu nhan theo in->type):

    cp export/firmware_overlay/model_config_int8.h <fw>/main/model_config.h
    cp export/firmware_overlay/models/det_model_int8.cc <fw>/main/models/det_model.cc
    cp export/firmware_overlay/models/det_model_int8.h  <fw>/main/models/det_model.h

## 1. model_config.h (ban int16 dang ship)

| muc | baseline | overlay int16 | overlay int8 (model_config_int8.h) |
|---|---|---|---|
| DET_ARENA_KB | 2048 | 3584 (peak live 2 949 120 B + meta + 10% -> 3279 KB, lam tron 512) | 2048 (1 730 308 B -> 1689 KB) |
| RESOLVER_SIZE | 12 | 18 | 18 |
| DET_MODEL_DATA | det_model | det_model (int16 array 530 032 B) | det_model_int8 (int8 array 452 352 B) |
| CONF_THRESH / NMS_IOU | 0.3 / 0.5 | 0.01f / 0.5f (do: 0.9689 mAP50) | 0.01f / 0.5f |
| DET_MAX_CAND | (khong co) | 2048 (det_t, 48 KB PSRAM) | 2048 |
| DET_LEVELS | (khong co) | 3 | 3 |
| DET_INPUT_H / DET_INPUT_W | (khong co) | 240 / 320 | 240 / 320 |
| DET_CHANNELS | (khong co) | KHONG dinh nghia o day - logic.h giu (tranh warning dinh nghia lai) | nhu vay |
| TXT_ARENA_KB | 128 | 128 | 128 |

REGISTER_OPS cua overlay (18 op that, ca hai ban giong nhau ve tap op):

    #define REGISTER_OPS(r) do { \
      (r).AddConv2D(); (r).AddDepthwiseConv2D(); (r).AddMul(); (r).AddAdd(); \
      (r).AddSub(); (r).AddMaxPool2D(); (r).AddPad(); (r).AddReshape(); \
      (r).AddTranspose(); (r).AddConcatenation(); (r).AddStridedSlice(); (r).AddSoftmax(); \
      (r).AddLogistic(); (r).AddReduceMax(); (r).AddSum(); (r).AddBatchMatMul(); \
      (r).AddQuantize(); (r).AddResizeNearestNeighbor(); \
    } while (0)

Model goc chi can 12 op; model moi can them BatchMatMul, Sum, StridedSlice, Softmax,
DepthwiseConv2D, Sub, Concatenation, ResizeNearestNeighbor, Logistic, Quantize.
De RESOLVER_SIZE 12 nhu baseline thi MicroInterpreter bao "Didn't find op for builtin
opcode" ngay khi Invoke(). Ban int16 co 628 op (int8: 586 op) nhung cung 18 loai;
ban int16 nhieu QUANTIZE hon (47 vs 5) - da co trong resolver.

## 2. logic.h

- Them  #define DET_CHANNELS (5 + NUM_CLASSES)  (= 12).
- Them khai bao  int decode_levels(const float *const *levels, const int *hs, const int *ws, int nl, float conf, float iou, det_t *out, int max);
- Giu nguyen det_t, decode_grid, NUM_CLASSES 7 (legacy van chay).

## 3. logic.c

- Them  static int sort_nms(det_t *out, int n, float iou, int max): qsort giam dan
  theo score roi NMS tung class - chinh la doan code cuoi decode_grid cu, tach ra ham.
- Them decode_levels() cho output 3 muc:
  - C = DET_CHANNELS = 12; quet tung muc l theo H,W cua tung muc.
  - score = v[0] - DA LA XAC SUAT (export head da bake sigmoid), KHONG sigmoid lai.
  - class = argmax(v[5..11]).
  - cx,cy,w,h = v[1..4] - da la phan so cua anh 240x320 (0..1), KHONG chia cho W/H.
  - Goc: (cx - w/2, cy - h/2, cx + w/2, cy + h/2) qua clamp01.
  - Dung thu thap khi n >= max (max la DET_MAX_CAND = 2048) - xem canh bao muc 5.
- decode_grid() giu nguyen cong thuc (legacy) nhung phan sort+NMS goi sort_nms().

## 4. infer.cc

- Them #include <stdlib.h>.
- Ho tro CA HAI dtype, tu nhan theo tensor input:
  - static int8_t s_lut8[256]; static int16_t s_lut16[256]; static int s_is16;
  - infer_init(): s_is16 = (in->type == kTfLiteInt16);
    kiem  if ((in->type != kTfLiteInt8 && in->type != kTfLiteInt16) ||
              in->bytes != IMG_BYTES * (s_is16 ? 2 : 1) || nout != DET_LEVELS)
    roi moi output dims->size == 4 && dims->data[3] == DET_CHANNELS.
  - LUT: int8  (int8)fminf(127, fmaxf(-128, roundf(v/255.f/scale + zp)))
         int16 (int16)fminf(32767, fmaxf(-32768, roundf(v/255.f/scale + zp)))
  - infer_detect(): chon  in->data.int16[i] = s_lut16[rgb[i]]  hoac  in->data.int8[i] = s_lut8[rgb[i]].
  - deq(): if (t->type == kTfLiteInt16) return (t->data.int16[i] - zp) * scale;
           else (q - zp) * scale.
- Buffer tinh: s_dec (float, PSRAM) chua toan bo 3 output da dequantize;
  s_cand (det_t[DET_MAX_CAND], PSRAM) la buffer ung vien truoc NMS.
- infer_detect(): dequant tung output vao s_dec, goi
  decode_levels(lv, hs, ws, nout, CONF_THRESH, NMS_IOU, s_cand, s_cand_n),
  cat ve max cua caller va memcpy ra out.
- Thu tu output cua TFLite KHONG phai thu tu muc: output index 0 la muc 32x40,
  index 1 la 64x80, index 2 la 16x20. decode_levels khong phu thuoc thu tu vi moi
  muc tu biet H,W (truyen hs[]/ws[] tu dims->data[1]/[2]).

## 5. CANH BAO quan trong: DET_MAX_CAND

decode_levels dung vong quet khi da thu du max ung vien. Neu dat max = 100
(giong max_det cua pipeline Python) thi chi 100 box dau tien duoc xet va mAP50
tut tu 0.9710 xuong 0.7125 (da do that, verify_firmware_int16.json). Vi vay infer.cc
luon giai ma vao buffer 2048 roi moi cat ve max. Giam DET_MAX_CAND xuong duoi ~1000
se mat do chinh xac (0.02/1024 van 0.9662 nhung 0.005 can 4096 de dat 0.9709).

## 6. Gia tri da kiem chung (decode C tren host, 120 anh val sach)

- infer.h KHONG doi (IMG_W 320, IMG_H 240, IMG_BYTES 230400).
- det_model: array int16 530 032 byte (det_model_int8: 452 352 byte), alignas(16),
  det_model_len tuong ung.
- eval_parity conf 0.0005 / iou 0.65 / max 512: 4125 dets, mAP50 0.9710 / 0.8606
  == Python FP32 (chenh 0.0000) -> decode dung tuyet doi.
- conf 0.01 / iou 0.5 / max 2048 (cau hinh da chot): 1348 dets, 0.9689 / 0.8556
  (delta -0.0021 vs FP32 0.9728).
- conf 0.005 / iou 0.5 / max 4096: 1638 dets, 0.9709 / 0.8564 (-0.0001).
- conf 0.3 / iou 0.5 (mac dinh baseline): 883 dets, 0.9463 / 0.8443 (-0.0247).

## 7. Canh bao artifact cu

model_int16_qat2d.tflite / model_int8_qat2d.tflite (ban DFL softmax 2-D dung
box.reshape(-1,reg_max) truc tiep, SAI thu tu) da bi xoa. Neu thay file qat2d o dau
do: do la ban loi (mAP50 0.19 / 0.07), dung dung. Ban dung la qat2dv2 ->
export/out/model_int16.tflite.
