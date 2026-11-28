#pragma once
/* ==========================================================================
 * model_config.h - OVERLAY cho model QAT v2b (int16 activations + int8 weights,
 * 3 muc stride 4/8/16, DFL + grid bake san trong graph).
 * Sinh boi export/gen_firmware.py tu model_int16_v2b.tflite, sau do chinh:
 *   - CONF_THRESH / NMS_IOU / MAX_DETS theo harness cham diem (tflite_common.py).
 *   - RESOLVER_SIZE 24 = 20 op detection + 4 op textcnn baseline (Less, Cast,
 *     Gather, FullyConnected) vi firmware nay giu textcnn cua baseline.
 * Thay the file main/model_config.h cua repo baseline.
 * ==========================================================================*/
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   det_model          /* det_model.cc: 608232 B (model_int16_v2b.tflite) */
#define TXT_MODEL_DATA   textcnn_model
#define VOCAB_DATA       vocab
#define VOCAB_LEN        vocab_len

/* ---- Detection IO (FULL INT8: int8 activations + int8 weights) ------------
 * input : 1x240x320x3 int8, scale = 1/255, zp = -128 -> LUT infer.cc: pixel-128
 * output: DET_LEVELS tensor NHWC int8, per-tensor scale/zp doc runtime
 *         (infer.cc widen int8->int16; decode_levels dung scale/zp cua int8):
 *   [1,64,80,12] stride 4 | [1,32,40,12] stride 8 | [1,16,20,12] stride 16
 *   ch0    = p_obj (xac suat, == max_c sigmoid(cls_c) kieu ultralytics)
 *   ch1..4 = cx, cy, w, h (phan so cua anh 320x240)
 *   ch5..11= xac suat 7 class
 * Thu tu output trong flatbuffer KHONG theo muc -> infer.cc doc dims tung tensor.
 * Decode (logic.c decode_levels): score = ch0, cls = argmax(ch5..11),
 * box = (cx±w/2, cy±h/2) clamp01, loc score < conf, NMS per-class IoU >= nguong.
 */
#define DET_INPUT_H      240
#define DET_INPUT_W      320
#define DET_LEVELS       3

/* Arena PSRAM: uoc theo lifetime tensor (peak ~3.93 MB + metadata ~146 KB + 10%). */
#define DET_ARENA_KB     2560   /* FULL INT8 v2b: arena ~2266 KB (peak live) */
/* Tong so o grid = 64*80 + 32*40 + 16*20 = 6720 < 8192 -> bo dem khong bao gio tran.
 * 8192 * sizeof(det_t)=24 B = 192 KB PSRAM, cap 1 lan trong infer_init. */
#define DET_MAX_CAND     8192
/* Intent TextCNN v2 (chung ket): 192.485 params int8, tflite 206.504 B.
 * Op dung: GATHER, CONV_2D, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED, SOFTMAX
 * (deu nam trong 24 op da dang ky). Arena PSRAM 256 KB cho an toan. */
#define TXT_ARENA_KB     256
/* Theo harness cham diem export/tflite_common.py: CONF_THR=0.0005, NMS_IOU=0.65, MAX_DET=100.
 * matrix_v2.json (vc320): int16_v2b mAP50 = 0.9846, cap 100 == cap 512. */
/* Live (chung ket): conf 0.30 loc box nhieu cua model int8; NMS 0.60.
 * (mAP harness dung 0.0005 chi de cham diem offline, khong dung tren thiet bi.) */
#define CONF_THRESH      0.30f
#define NMS_IOU          0.50f

/* 20 op cua model detection (doc tu flatbuffer, xem firmware_meta.json)
 * + 4 op textcnn (Cast, FullyConnected, Gather, Less). Intent v2 (chung ket)
 * chi dung tap con: Gather, Conv2D, MaxPool2D, Reshape, FullyConnected, Softmax
 * -> khong can them op. Doi model -> AllocateTensors loi se bao op thieu. */
#define RESOLVER_SIZE    24
#define REGISTER_OPS(r) do { \
    (r).AddAdd(); \
    (r).AddBatchMatMul(); \
    (r).AddCast(); \
    (r).AddConcatenation(); \
    (r).AddConv2D(); \
    (r).AddDepthwiseConv2D(); \
    (r).AddFullyConnected(); \
    (r).AddGather(); \
    (r).AddLess(); \
    (r).AddLogistic(); \
    (r).AddMaximum(); \
    (r).AddMaxPool2D(); \
    (r).AddMinimum(); \
    (r).AddMul(); \
    (r).AddPad(); \
    (r).AddQuantize(); \
    (r).AddReduceMax(); \
    (r).AddReshape(); \
    (r).AddResizeNearestNeighbor(); \
    (r).AddSoftmax(); \
    (r).AddStridedSlice(); \
    (r).AddSub(); \
    (r).AddSum(); \
    (r).AddTranspose(); \
} while (0)