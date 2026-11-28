#pragma once
/* ==========================================================================
 * model_config.h - OVERLAY cho model export 3 muc (stride 4/8/16, DFL bake san).
 * AUTO-GENERATED boi export/gen_firmware.py tu model_int8_relu6e40.tflite - KHONG sua tay.
 * Thay the file main/model_config.h cua repo baseline.
 * ==========================================================================
 * Khac baseline:
 *   - RESOLVER_SIZE 20 (baseline 12) va REGISTER_OPS dung danh sach op THAT cua
 *     model int8 (doc tu flatbuffer). Chi dung 20 op, xem REGISTER_OPS.
 *   - Them DET_INPUT_H/W, DET_LEVELS, DET_LEVEL*_H/W, DET_CHANNELS cho infer.cc moi.
 *   - DET_ARENA_KB 1536: uoc tinh theo lifetime cua tensor (peak 1329280 B
 *     tai op #3 + metadata 75152 B + 10% duty) = 1544875 B.
 *     Arena van cap tu PSRAM (heap_caps_aligned_alloc MALLOC_CAP_SPIRAM).
 *   - Giu nguyen phan textcnn / vocab (khong doi).
 * ==========================================================================*/
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   det_model          /* mang sinh boi gen_c_array.py, xem --ccname */
#define TXT_MODEL_DATA   textcnn_model
#define VOCAB_DATA       vocab
#define VOCAB_LEN        vocab_len

/* ---- Detection model IO (int8, full-integer) -------------------------------
 * input : 1x240x320x3 int8, scale=1/255, zero_point=-128  (== pixel - 128, LUT infer.cc)
 * output: DET_LEVELS tensor NHWC 1xHxWx12, int8, per-tensor scale/zp lay tu tensor
 *   ch0    = p_obj  (xac suat)
 *   ch1..4 = cx, cy, w, h  (phan so cua anh goc 240x320)
 *   ch5..11= xac suat 7 class
 * Thu tu output trong flatbuffer KHONG theo muc: (32x40), (64x80), (16x20).
 * infer.cc doc dims tung tensor -> khong phu thuoc thu tu.
 */
#define DET_INPUT_H      240
#define DET_INPUT_W      320
#define DET_LEVELS       3
/* DET_CHANNELS (= 5 + NUM_CLASSES = 12) do logic.h dinh nghia, khong dinh nghia lai o day. */
/* muc 0: 60x80 (stride 4), muc 1: 30x40 (stride 8), muc 2: 15x20 (stride 16)
 * (240x320 chia 4); model chay tren anh da pad 8 dong tren/duoi -> 256x320 noi bo */

#define DET_ARENA_KB     1536
/* So box ung vien toi da TRUOC NMS (decode_levels dung som khi day).
 * Do tren 120 anh val sach voi model int16: max 100 -> mAP50 0.7125; 512 -> 0.9602;
 * 1024 -> 0.9662 (conf 0.02); 2048 -> 0.9689 (conf 0.01); 4096/conf 0.005 -> 0.9709
 * (== moc eval python 0.9710). Chon 2048 (~48 KB PSRAM cho det_t 24 B) + conf 0.01:
 * mAP50 0.9689, delta -0.0039 so voi FP32, 1348 box/anh. Tang len 4096 neu can. */
#define DET_MAX_CAND     2048
#define TXT_ARENA_KB     256
/* 0.3f (baseline) -> 0.9463 mAP50; 0.01f -> 0.9689. Firmware tu loc lai theo nguong
 * rieng cua ung dung neu can, nhung KHONG nen dat cao hon 0.05f khi cham diem mAP.
 * CONF_THRESH la SAN detect: giu box score thap cho cau LIST (lop hiem nhu toy_car
 * chi dat ~0.3-0.47). Nguong hien thi / dem / tra loi nam o ANSWER_THR_CLASS
 * (logic.c) va LIST_THR (logic.c). */
#define CONF_THRESH      0.20f
#define NMS_IOU          0.50f

/* Op that cua model (so lan xuat hien):
 *   ADD                        38
 *   BATCH_MATMUL               4
 *   CONCATENATION              22
 *   CONV_2D                    101
 *   DEPTHWISE_CONV_2D          14
 *   LOGISTIC                   3
 *   MAX_POOL_2D                3
 *   MUL                        35
 *   PAD                        7
 *   QUANTIZE                   3
 *   REDUCE_MAX                 3
 *   RESHAPE                    27
 *   RESIZE_NEAREST_NEIGHBOR    3
 *   SOFTMAX                    5
 *   STRIDED_SLICE              38
 *   SUB                        9
 *   SUM                        3
 *   TRANSPOSE                  64
 * Fused activation phai dang ky them: khong co
 * Doi model -> AllocateTensors loi se bao ten op thieu: them vao REGISTER_OPS
 * va tang RESOLVER_SIZE.
 */
#define RESOLVER_SIZE    20
#define REGISTER_OPS(r) do { \
    (r).AddAdd(); \
    (r).AddBatchMatMul(); \
    (r).AddConcatenation(); \
    (r).AddConv2D(); \
    (r).AddDepthwiseConv2D(); \
    (r).AddFullyConnected(); \
    (r).AddGather(); \
    (r).AddLogistic(); \
    (r).AddMaxPool2D(); \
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
