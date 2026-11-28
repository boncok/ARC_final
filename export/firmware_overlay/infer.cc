#include "infer.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"

/* ============================================================================
 * infer.cc - OVERLAY cho model export 3 muc (stride 4/8/16, DFL bake san).
 * Khac baseline o:
 *   - infer_init(): kiem tra 3 output NHWC ...x12 thay vi 1 output ...x12
 *   - infer_detect(): dequant tung output vao 1 buffer float PSRAM, goi
 *                     decode_levels() (logic.c) thay cho decode_grid()
 *   - du lieu ra da la XAC SUAT + toa do chuan hoa, khong sigmoid lan nua
 *   - HO TRO CA int8 VA int16 cho detection model (ban int16 = int16 activations
 *     + int8 weights, mAP gan bang FP32). Kieu duoc phat hien tu tensor luc init:
 *     chi phi 1 lan 256 phep tinh LUT; vong lap invoke khong re nhanh them.
 * ==========================================================================*/

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det, *s_txt;
static int8_t s_lut8[256];            /* pixel 0..255 -> int8 da quantize  (model int8) */
static int16_t s_lut16[256];          /* pixel 0..255 -> int16 da quantize (model int16) */
static int s_is16;                    /* 1 = detection model dung int16 activation */
static float *s_dec;                  /* PSRAM: 3 output da dequantize */
static int s_dec_n;
/* Buffer ung vien TRUOC NMS. decode_levels() dung som khi day -> neu bang max
 * nho (100) thi NMS chi nhin thay 100 box quet dau tien va mAP tut (do duoc:
 * conf 0.0005, max 100 -> mAP50 0.72; max 512 -> 0.97). Vi vay giai ma vao
 * buffer 512 roi moi cat ve max cua caller. */
static det_t *s_cand;
static int s_cand_n;

static tflite::MicroInterpreter *load(const unsigned char *data, int arena_kb, const char *name)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "%s: sai schema version", name); return nullptr; }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM);
    if (!arena) { ESP_LOGE(TAG, "%s: khong cap phat duoc %d KB PSRAM", name, arena_kb); return nullptr; }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024);
    if (it->AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "%s: AllocateTensors loi (xem log op thieu)", name); return nullptr; }
    ESP_LOGI(TAG, "%s OK | arena dung %u / %d KB", name, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

int infer_init(void)
{
    s_det = load(DET_MODEL_DATA, DET_ARENA_KB, "detection");
    s_txt = load(TXT_MODEL_DATA, TXT_ARENA_KB, "textcnn");
    if (!s_det || !s_txt) { s_det = s_txt = nullptr; return -1; }

    TfLiteTensor *in = s_det->input(0);
    const int nout = (int)s_det->outputs_size();
    s_is16 = (in->type == kTfLiteInt16);
    if ((in->type != kTfLiteInt8 && in->type != kTfLiteInt16) ||
        in->bytes != IMG_BYTES * (s_is16 ? 2 : 1) || nout != DET_LEVELS) {
        ESP_LOGE(TAG, "detection: can input int8/int16 1x%dx%dx3 + %d output, thuc te type=%d bytes=%u output=%d",
                 IMG_H, IMG_W, DET_LEVELS, (int)in->type, (unsigned)in->bytes, nout);
        s_det = s_txt = nullptr;
        return -1;
    }
    s_dec_n = 0;
    for (int i = 0; i < nout; i++) {
        TfLiteTensor *o = s_det->output(i);
        if (o->dims->size != 4 || o->dims->data[3] != DET_CHANNELS) {
            ESP_LOGE(TAG, "detection: output %d sai shape, can NHWC ...x%d", i, DET_CHANNELS);
            s_det = s_txt = nullptr;
            return -1;
        }
        s_dec_n += o->dims->data[1] * o->dims->data[2] * DET_CHANNELS;
    }
    s_dec = (float *)heap_caps_malloc((size_t)s_dec_n * sizeof(float), MALLOC_CAP_SPIRAM);
    if (!s_dec) { ESP_LOGE(TAG, "detection: khong cap phat duoc %d float PSRAM", s_dec_n); s_det = s_txt = nullptr; return -1; }
    s_cand_n = DET_MAX_CAND;
    s_cand = (det_t *)heap_caps_malloc((size_t)s_cand_n * sizeof(det_t), MALLOC_CAP_SPIRAM);
    if (!s_cand) { ESP_LOGE(TAG, "detection: khong cap phat duoc %d det PSRAM", s_cand_n); s_det = s_txt = nullptr; return -1; }
    ESP_LOGI(TAG, "detection: %d output, %d float giai ma (%.0f KB PSRAM)", nout, s_dec_n,
             s_dec_n * sizeof(float) / 1024.f);

    if (s_is16) {
        for (int v = 0; v < 256; v++)
            s_lut16[v] = (int16_t)fminf(32767, fmaxf(-32768, roundf(v / 255.f / in->params.scale + in->params.zero_point)));
    } else {
        for (int v = 0; v < 256; v++)
            s_lut8[v] = (int8_t)fminf(127, fmaxf(-128, roundf(v / 255.f / in->params.scale + in->params.zero_point)));
    }

    if (s_txt->output(0)->dims->data[s_txt->output(0)->dims->size - 1] != NUM_INTENTS) {
        ESP_LOGE(TAG, "textcnn: output can %d intent", NUM_INTENTS);
        s_det = s_txt = nullptr;
        return -1;
    }
    ESP_LOGI(TAG, "vocab %d tu", VOCAB_LEN);
    return 0;
}

static float deq(const TfLiteTensor *t, int i)
{
    if (t->type == kTfLiteInt8) return (t->data.int8[i] - t->params.zero_point) * t->params.scale;
    if (t->type == kTfLiteInt16) return (t->data.int16[i] - t->params.zero_point) * t->params.scale;
    return t->data.f[i];
}

int infer_detect(const uint8_t *rgb, det_t *out, int max)
{
    if (!s_det || !s_dec || !s_cand) return -1;
    TfLiteTensor *in = s_det->input(0);
    if (s_is16) { for (int i = 0; i < IMG_BYTES; i++) in->data.int16[i] = s_lut16[rgb[i]]; }
    else        { for (int i = 0; i < IMG_BYTES; i++) in->data.int8[i]  = s_lut8[rgb[i]]; }
    if (s_det->Invoke() != kTfLiteOk) return -1;

    const int nout = (int)s_det->outputs_size();
    const float *lv[DET_LEVELS];
    int hs[DET_LEVELS], ws[DET_LEVELS];
    float *p = s_dec;
    for (int i = 0; i < nout; i++) {
        TfLiteTensor *o = s_det->output(i);
        const int H = o->dims->data[1], W = o->dims->data[2], n = H * W * DET_CHANNELS;
        for (int j = 0; j < n; j++) p[j] = deq(o, j);
        lv[i] = p; hs[i] = H; ws[i] = W;
        p += n;
    }
    int nd = decode_levels(lv, hs, ws, nout, CONF_THRESH, NMS_IOU, s_cand, s_cand_n);
    if (nd < 0) return -1;
    if (max > 0 && nd > max) nd = max;
    if (nd > 0) memcpy(out, s_cand, (size_t)nd * sizeof(det_t));
    return nd;
}

int infer_intent(const char *norm_q)
{
    if (!s_txt) return -1;
    int32_t ids[SEQ_LEN];
    tokenize(norm_q, VOCAB_DATA, VOCAB_LEN, ids);
    TfLiteTensor *in = s_txt->input(0);
    for (int i = 0; i < SEQ_LEN; i++) {
        if (in->type == kTfLiteInt64) in->data.i64[i] = ids[i];
        else if (in->type == kTfLiteInt32) in->data.i32[i] = ids[i];
        else if (in->type == kTfLiteFloat32) in->data.f[i] = ids[i];
        else { ESP_LOGE(TAG, "textcnn: kieu input %d chua ho tro", in->type); return -1; }
    }
    if (s_txt->Invoke() != kTfLiteOk) return -1;
    TfLiteTensor *o = s_txt->output(0);
    int best = 0;
    for (int k = 1; k < NUM_INTENTS; k++) if (deq(o, k) > deq(o, best)) best = k;
    return best;
}