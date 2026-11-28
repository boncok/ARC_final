#include "infer.h"
#include <math.h>
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"

#ifndef PROFILE_DET
#define PROFILE_DET 0
#endif

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det, *s_txt;
#if PROFILE_DET
static tflite::MicroProfiler *s_prof;   /* do per-op trong 1 lan Invoke dau */
static int s_prof_calls;
#endif
static bool s_raw;                      /* model xuat raw-DPL (6 output) thay vi decode san */
static TfLiteTensor *s_raw_cls[DET_LEVELS], *s_raw_dfl[DET_LEVELS];
static int16_t s_lut16[256];          /* pixel 0..255 -> int16 quantize (scale 1/32767, zp 0) */
static int8_t  s_lut8[256];           /* pixel 0..255 -> int8 quantize (model int8, scale 1/255, zp -128) */
static bool    s_in_i8;               /* detect input la int8 (model int8) */
static int16_t *s_out16;              /* PSRAM: widen output int8 -> int16 cho decode_levels */
static int     s_lv_off[DET_LEVELS];  /* offset trong s_out16 theo muc */
static det_t  *s_cand;                /* PSRAM: ung vien truoc NMS, cap 1 lan */

static tflite::MicroInterpreter *load(const unsigned char *data, int arena_kb, const char *name,
                                      tflite::MicroProfiler *prof = nullptr)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) { ESP_LOGE(TAG, "%s: sai schema version", name); return nullptr; }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM);
    if (!arena) { ESP_LOGE(TAG, "%s: khong cap phat duoc %d KB PSRAM", name, arena_kb); return nullptr; }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024, nullptr, prof);
    if (it->AllocateTensors() != kTfLiteOk) { ESP_LOGE(TAG, "%s: AllocateTensors loi (xem log op thieu)", name); return nullptr; }
    ESP_LOGI(TAG, "%s OK | arena dung %u / %d KB", name, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

int infer_init(void)
{
#if PROFILE_DET
    s_prof = new tflite::MicroProfiler();
    s_det = load(DET_MODEL_DATA, DET_ARENA_KB, "detection", s_prof);
#else
    s_det = load(DET_MODEL_DATA, DET_ARENA_KB, "detection");
#endif
    s_txt = load(TXT_MODEL_DATA, TXT_ARENA_KB, "textcnn");
    if (!s_det || !s_txt) { s_det = s_txt = nullptr; return -1; }

    TfLiteTensor *in = s_det->input(0);
    s_in_i8 = in->type == kTfLiteInt8;
    s_raw = s_det->outputs_size() == 2 * DET_LEVELS;
    if ((!s_in_i8 && in->type != kTfLiteInt16) || in->bytes != IMG_BYTES * (s_in_i8 ? 1 : 2)
        || (!s_raw && s_det->outputs_size() != DET_LEVELS)) {
        ESP_LOGE(TAG, "detection: can input int8/int16 1x240x320x3 va %d (baked) hoac %d (raw-DPL) output",
                 DET_LEVELS, 2 * DET_LEVELS);
        s_det = s_txt = nullptr;
        return -1;
    }
    bool out_i8 = false;
    if (s_raw) {
        int hs[DET_LEVELS] = {0}, nH = 0;
        for (int k = 0; k < s_det->outputs_size(); k++) {
            TfLiteTensor *o = s_det->output(k);
            if (o->type != kTfLiteInt8 || o->dims->size != 4
                || (o->dims->data[3] != NUM_CLASSES && o->dims->data[3] != 4 * DFL_BINS)) {
                ESP_LOGE(TAG, "raw output %d can int8 NHWC ...x%d hoac ...x%d", k,
                         NUM_CLASSES, 4 * DFL_BINS);
                s_det = s_txt = nullptr;
                return -1;
            }
            int h = o->dims->data[1], seen = 0;
            for (int i = 0; i < nH; i++) if (hs[i] == h) seen = 1;
            if (!seen) {
                if (nH >= DET_LEVELS) { s_det = s_txt = nullptr; return -1; }
                hs[nH++] = h;
            }
        }
        if (nH != DET_LEVELS) { ESP_LOGE(TAG, "raw: can %d muc", DET_LEVELS); s_det = s_txt = nullptr; return -1; }
        for (int i = 0; i < DET_LEVELS; i++)                    /* sap xep H giam dan = stride tang */
            for (int j = i + 1; j < DET_LEVELS; j++)
                if (hs[j] > hs[i]) { int t = hs[i]; hs[i] = hs[j]; hs[j] = t; }
        for (int i = 0; i < DET_LEVELS; i++) {
            s_raw_cls[i] = s_raw_dfl[i] = nullptr;
            for (int k = 0; k < s_det->outputs_size(); k++) {
                TfLiteTensor *o = s_det->output(k);
                if (o->dims->data[1] != hs[i]) continue;
                if (o->dims->data[3] == NUM_CLASSES) s_raw_cls[i] = o;
                else s_raw_dfl[i] = o;
            }
            if (!s_raw_cls[i] || !s_raw_dfl[i]) {
                ESP_LOGE(TAG, "raw: muc H=%d thieu cls hoac dfl", hs[i]);
                s_det = s_txt = nullptr;
                return -1;
            }
        }
    } else {
        for (int k = 0; k < DET_LEVELS; k++) {
            TfLiteTensor *o = s_det->output(k);
            if ((o->type != kTfLiteInt16 && o->type != kTfLiteInt8) || o->dims->size != 4
                || o->dims->data[3] != 5 + NUM_CLASSES) {
                ESP_LOGE(TAG, "detection: output %d can int8/int16 NHWC ...x%d", k, 5 + NUM_CLASSES);
                s_det = s_txt = nullptr;
                return -1;
            }
            if (o->type == kTfLiteInt8) out_i8 = true;
        }
    }
    for (int v = 0; v < 256; v++) {
        s_lut16[v] = (int16_t)fminf(32767.f, fmaxf(-32768.f, roundf(v / 255.f / in->params.scale + in->params.zero_point)));
        s_lut8[v] = (int8_t)fminf(127.f, fmaxf(-128.f, roundf(v / 255.f / in->params.scale + in->params.zero_point)));
    }
    if (out_i8 && !s_raw) {
        /* Model int8: widen output ra int16 (gia tri nguyen giu nguyen); decode_levels
         * dung scale/zp cua tensor int8 nen ket qua dequant khong doi. */
        int total = 0;
        for (int k = 0; k < DET_LEVELS; k++) {
            TfLiteTensor *o = s_det->output(k);
            s_lv_off[k] = total;
            total += o->dims->data[1] * o->dims->data[2] * o->dims->data[3];
        }
        s_out16 = (int16_t *)heap_caps_malloc((size_t)total * sizeof(int16_t), MALLOC_CAP_SPIRAM);
        if (!s_out16) {
            ESP_LOGE(TAG, "khong cap phat duoc %d KB PSRAM cho output int8->int16", total * 2 / 1024);
            s_det = s_txt = nullptr;
            return -1;
        }
    }

    s_cand = (det_t *)heap_caps_malloc(DET_MAX_CAND * sizeof(det_t), MALLOC_CAP_SPIRAM);
    if (!s_cand) {
        ESP_LOGE(TAG, "khong cap phat duoc %u KB PSRAM cho bo dem ung vien", (unsigned)(DET_MAX_CAND * sizeof(det_t) / 1024));
        s_det = s_txt = nullptr;
        return -1;
    }

    if (s_txt->output(0)->dims->data[s_txt->output(0)->dims->size - 1] != NUM_INTENTS) {
        ESP_LOGE(TAG, "textcnn: output can %d intent", NUM_INTENTS);
        s_det = s_txt = nullptr;
        return -1;
    }
    ESP_LOGI(TAG, "vocab %d tu | detect %s", VOCAB_LEN, s_in_i8 ? "int8" : "int16");
    return 0;
}

static float deq(const TfLiteTensor *t, int i)
{
    return t->type == kTfLiteInt8 ? (t->data.int8[i] - t->params.zero_point) * t->params.scale : t->data.f[i];
}

int infer_detect(const uint8_t *rgb, det_t *out, int max)
{
    if (!s_det || !s_cand) return -1;
    TfLiteTensor *in = s_det->input(0);
    if (s_in_i8)
        for (int i = 0; i < IMG_BYTES; i++) in->data.int8[i] = s_lut8[rgb[i]];
    else
        for (int i = 0; i < IMG_BYTES; i++) in->data.i16[i] = s_lut16[rgb[i]];
    if (s_det->Invoke() != kTfLiteOk) return -1;
#if PROFILE_DET
    if (s_prof) {
        if (s_prof_calls++ == 0) {
            ESP_LOGI(TAG, "PROFILE_BEGIN (us per op)");
            s_prof->Log();
            ESP_LOGI(TAG, "PROFILE_END");
        }
        s_prof->ClearEvents();
    }
#endif
    if (s_raw) {
        raw_level_t rl[DET_LEVELS];
        for (int k = 0; k < DET_LEVELS; k++) {
            TfLiteTensor *c = s_raw_cls[k], *d = s_raw_dfl[k];
            int H = c->dims->data[1], W = c->dims->data[2];
            rl[k].cls = c->data.int8;
            rl[k].dfl = d->data.int8;
            rl[k].H = H; rl[k].W = W;
            rl[k].sx = (float)DET_INPUT_W / W;
            rl[k].sy = (float)(DET_INPUT_H + 16) / H;   /* pad 8 tren + 8 duoi */
            rl[k].img_w = (float)DET_INPUT_W;
            rl[k].img_h = (float)DET_INPUT_H;
            rl[k].pad = 8.f;
            rl[k].cls_scale = c->params.scale; rl[k].cls_zp = c->params.zero_point;
            rl[k].dfl_scale = d->params.scale; rl[k].dfl_zp = d->params.zero_point;
        }
        return decode_raw(rl, DET_LEVELS, CONF_THRESH, NMS_IOU, out, max, s_cand, DET_MAX_CAND);
    }
    /* Thu tu output trong flatbuffer khong theo muc -> doc dims tung tensor. */
    level16_t lv[DET_LEVELS];
    for (int k = 0; k < DET_LEVELS; k++) {
        TfLiteTensor *o = s_det->output(k);
        lv[k].H = o->dims->data[1];
        lv[k].W = o->dims->data[2];
        lv[k].scale = o->params.scale;
        lv[k].zp = o->params.zero_point;
        if (o->type == kTfLiteInt8) {
            const int8_t *src = o->data.int8;
            int16_t *dst = s_out16 + s_lv_off[k];
            int n = lv[k].H * lv[k].W * (5 + NUM_CLASSES);
            for (int j = 0; j < n; j++) dst[j] = src[j];
            lv[k].g = dst;
        } else {
            lv[k].g = o->data.i16;
        }
    }
    return decode_levels(lv, DET_LEVELS, CONF_THRESH, NMS_IOU, out, max, s_cand, DET_MAX_CAND);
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
