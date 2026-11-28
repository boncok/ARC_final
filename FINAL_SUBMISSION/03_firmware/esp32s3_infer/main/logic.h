/* Logic thuan C (khong phu thuoc IDF) -> test duoc tren may host: test/test_logic.c */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NUM_CLASSES 7   /* thu tu = classes.txt cua dataset */
#define NUM_INTENTS 5   /* sorted(df.intent.unique()) trong baseline.ipynb */
#define SEQ_LEN     32

extern const char *const CLASS_NAMES[NUM_CLASSES];
extern const char *const INTENT_NAMES[NUM_INTENTS];
/* Nguong score theo lop cho hien thi + COUNT/EXIST/LOCATION (tu tune tren val). */
extern const float ANSWER_THR_CLASS[NUM_CLASSES];

typedef struct { int cls; float score, x1, y1, x2, y2; } det_t;   /* toa do chuan hoa 0..1 */

/* g: output da dequantize, layout NHWC [H][W][5+NUM_CLASSES] = obj, tx, ty, w, h, cls logits */
int decode_grid(const float *g, int H, int W, float conf, float iou, det_t *out, int max);

/* Model export 3 muc (DFL + grid bake san): g int16 [H][W][5+NUM_CLASSES],
 * ch0 = p_obj (xac suat), ch1..4 = cx,cy,w,h (phan so cua anh), ch5..11 = class probs.
 * score = ch0, cls = argmax(ch5..11). NMS per-class, suppress khi IoU >= nguong
 * (giong detlib.nms cua harness cham diem). cand: bo dem TRUOC NMS, max_cand >= tong so o grid. */
typedef struct { const int16_t *g; int H, W; float scale; int zp; } level16_t;
int decode_levels(const level16_t *lv, int nlv, float conf, float iou,
                  det_t *out, int max, det_t *cand, int max_cand);

/* Raw-DPL export: moi muc 2 tensor int8 NHWC [H][W][NUM_CLASSES] (prob sigmoid)
 * va [H][W][4*16] (logits DFL). Giai ma softmax + ky vong tren MCU (float). */
#define DFL_BINS 16
typedef struct {
    const int8_t *cls;   /* H*W*NUM_CLASSES */
    const int8_t *dfl;   /* H*W*4*DFL_BINS */
    int H, W;
    float sx, sy;        /* pixel tren o luoi (padded): 320/W, 256/H */
    float img_w, img_h;  /* 320, 240 */
    float pad;           /* 8 dong pad tren */
    float cls_scale, dfl_scale;
    int cls_zp, dfl_zp;
} raw_level_t;
int decode_raw(const raw_level_t *lv, int nlv, float conf, float iou,
               det_t *out, int max, det_t *cand, int max_cand);

/* lowercase, ky tu khong phai [a-z0-9_] -> ' ' (giong re.findall(r"\w+") tren chuoi khong dau) */
void normalize_text(char *s);

/* vocab[k] co id k+2; 0 = pad, 1 = unknown */
void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN]);

void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz);

#ifdef __cplusplus
}
#endif
