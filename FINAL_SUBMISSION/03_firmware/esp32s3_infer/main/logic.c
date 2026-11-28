#include "logic.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const CLASS_NAMES[NUM_CLASSES] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car"};
const char *const INTENT_NAMES[NUM_INTENTS] = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"};
/* Exact-count tren 120 anh val (QAT int8): 0.817 (0.45 deu) -> 0.825 (bang nay).
 * bottle ha 0.30 de bat chai nho nam ngang (score ~0.36-0.40). */
const float ANSWER_THR_CLASS[NUM_CLASSES] = {0.450f, 0.412f, 0.663f, 0.638f, 0.600f, 0.688f, 0.587f};  /* tuned on 320 val imgs for model qat_da4 (int8) */

static const char *const VN[NUM_CLASSES] = {"chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"};
/* tu khoa (khong dau) de biet cau hoi nhac toi class nao */
static const char *const KW[NUM_CLASSES][4] = {
    {"chai"}, {"coc", "tach", "ly"}, {"thoai", "smartphone"}, {"sach"},
    {"chuot"}, {"hop", "thung"}, {"xe", "oto"},
};

static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static int by_score(const void *a, const void *b)
{
    float d = ((const det_t *)b)->score - ((const det_t *)a)->score;
    return (d > 0) - (d < 0);
}

static float box_iou(const det_t *a, const det_t *b)
{
    float w = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
    float h = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
    if (w <= 0 || h <= 0) return 0;
    float inter = w * h;
    float u = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return u > 0 ? inter / u : 0;
}

/* Loc trung cho dem/vat the: cung mot vat co the bi model int8 doan 2 lan
 * (box lech -> IoU thap) hoac 2 lop khac nhau (IoU gan 1).
 * GT val: khong co cap box KHAC LOP nao chong > 0.43 -> cross 0.50 la an toan. */
#define CROSS_IOU  0.50f   /* khac lop nhung chong nhau -> cung vat */
#define DUP_CDIST  0.55f   /* cung lop, tam gan nhau theo kich thuoc box */

/* Nguong tra loi: LIST can soi lop hiem (toy_car chi ~0.3-0.47) nen ha thap;
 * COUNT/EXIST/LOCATION dung ANSWER_THR_CLASS theo lop. Display dung cung bang. */
#define LIST_THR    0.25f
#define MIN_W      0.03f   /* box vun / sat bien */
#define MIN_H      0.02f
#define MIN_AREA   0.002f

static int same_object(const det_t *a, const det_t *b, float iou_thr)
{
    float iou = box_iou(a, b);
    float acx = (a->x1 + a->x2) * 0.5f, acy = (a->y1 + a->y2) * 0.5f;
    float bcx = (b->x1 + b->x2) * 0.5f, bcy = (b->y1 + b->y2) * 0.5f;
    float s = fminf(fminf(a->x2 - a->x1, a->y2 - a->y1), fminf(b->x2 - b->x1, b->y2 - b->y1));
    float dx = acx - bcx, dy = acy - bcy;
    int close = s > 0 && dx * dx + dy * dy < (DUP_CDIST * s) * (DUP_CDIST * s);
    if (a->cls != b->cls) return iou >= CROSS_IOU || close;  /* khac lop: IoU cao hoac tam gan */
    return iou >= iou_thr || close;
}

/* = decode_boxes + softmax + batched_nms trong baseline.ipynb */
int decode_grid(const float *g, int H, int W, float conf, float iou, det_t *out, int max)
{
    const int C = 5 + NUM_CLASSES;
    int n = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *v = g + (y * W + x) * C;
            int best = 0;
            for (int k = 1; k < NUM_CLASSES; k++) if (v[5 + k] > v[5 + best]) best = k;
            float sum = 0;
            for (int k = 0; k < NUM_CLASSES; k++) sum += expf(v[5 + k] - v[5 + best]);
            float score = sig(v[0]) / sum;
            if (score < conf || n >= max) continue;
            float cx = (sig(v[1]) + x) / W, cy = (sig(v[2]) + y) / H, w = sig(v[3]), h = sig(v[4]);
            out[n++] = (det_t){best, score, clamp01(cx - w / 2), clamp01(cy - h / 2),
                               clamp01(cx + w / 2), clamp01(cy + h / 2)};
        }
    qsort(out, n, sizeof(det_t), by_score);
    int keep = 0;
    for (int i = 0; i < n; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (same_object(&out[j], &out[i], iou)) ok = 0;
        if (ok) out[keep++] = out[i];
    }
    return keep;
}

int decode_levels(const level16_t *lv, int nlv, float conf, float iou,
                  det_t *out, int max, det_t *cand, int max_cand)
{
    const int C = 5 + NUM_CLASSES;
    int n = 0;
    for (int l = 0; l < nlv; l++) {
        const level16_t *L = &lv[l];
        for (int y = 0; y < L->H; y++)
            for (int x = 0; x < L->W; x++) {
                const int16_t *v = L->g + (y * L->W + x) * C;
                float score = (v[0] - L->zp) * L->scale;
                if (score < conf || n >= max_cand) continue;
                int best = 0;
                for (int k = 1; k < NUM_CLASSES; k++) if (v[5 + k] > v[5 + best]) best = k;
                float cx = (v[1] - L->zp) * L->scale, cy = (v[2] - L->zp) * L->scale;
                float w = (v[3] - L->zp) * L->scale, h = (v[4] - L->zp) * L->scale;
                float x1 = clamp01(cx - w / 2), y1 = clamp01(cy - h / 2);
                float x2 = clamp01(cx + w / 2), y2 = clamp01(cy + h / 2);
                float bw = x2 - x1, bh = y2 - y1;
                if (bw <= 0 || bh <= 0) continue;
                if (bw < MIN_W || bh < MIN_H || bw * bh < MIN_AREA) continue;
                if (((x1 <= 0.002f || x2 >= 0.998f) && bw < 0.08f) ||
                    ((y1 <= 0.002f || y2 >= 0.998f) && bh < 0.08f)) continue;
                cand[n++] = (det_t){best, score, x1, y1, x2, y2};
            }
    }
    qsort(cand, n, sizeof(det_t), by_score);
    int keep = 0;
    for (int i = 0; i < n && keep < max; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (same_object(&out[j], &cand[i], iou)) ok = 0;
        if (ok) out[keep++] = cand[i];
    }
    return keep;
}

static float dfl_expect(const int8_t *p, const raw_level_t *L)
{
    float v[DFL_BINS], mx = -1e9f;
    for (int i = 0; i < DFL_BINS; i++) {
        v[i] = (p[i] - L->dfl_zp) * L->dfl_scale;
        if (v[i] > mx) mx = v[i];
    }
    float s = 0, acc = 0;
    for (int i = 0; i < DFL_BINS; i++) {
        float e = expf(v[i] - mx);
        s += e;
        acc += e * (float)i;
    }
    return acc / s;
}

int decode_raw(const raw_level_t *lv, int nlv, float conf, float iou,
               det_t *out, int max, det_t *cand, int max_cand)
{
    int n = 0;
    for (int l = 0; l < nlv; l++) {
        const raw_level_t *L = &lv[l];
        for (int y = 0; y < L->H; y++)
            for (int x = 0; x < L->W; x++) {
                int idx = y * L->W + x;
                const int8_t *cp = L->cls + idx * NUM_CLASSES;
                int best = 0;
                float score = (cp[0] - L->cls_zp) * L->cls_scale;
                for (int k = 1; k < NUM_CLASSES; k++) {
                    float p = (cp[k] - L->cls_zp) * L->cls_scale;
                    if (p > score) { score = p; best = k; }
                }
                if (score < conf || n >= max_cand) continue;
                const int8_t *dp = L->dfl + idx * (4 * DFL_BINS);
                float left = dfl_expect(dp + 0 * DFL_BINS, L);
                float top = dfl_expect(dp + 1 * DFL_BINS, L);
                float right = dfl_expect(dp + 2 * DFL_BINS, L);
                float bottom = dfl_expect(dp + 3 * DFL_BINS, L);
                float cx = ((float)x + 0.5f + (right - left) * 0.5f) * L->sx / L->img_w;
                float cy = (((float)y + 0.5f + (bottom - top) * 0.5f) * L->sy - L->pad) / L->img_h;
                float w = (left + right) * L->sx / L->img_w;
                float h = (top + bottom) * L->sy / L->img_h;
                float x1 = clamp01(cx - w / 2), y1 = clamp01(cy - h / 2);
                float x2 = clamp01(cx + w / 2), y2 = clamp01(cy + h / 2);
                float bw = x2 - x1, bh = y2 - y1;
                if (bw <= 0 || bh <= 0) continue;
                if (bw < MIN_W || bh < MIN_H || bw * bh < MIN_AREA) continue;
                if (((x1 <= 0.002f || x2 >= 0.998f) && bw < 0.08f) ||
                    ((y1 <= 0.002f || y2 >= 0.998f) && bh < 0.08f)) continue;
                cand[n++] = (det_t){best, score, x1, y1, x2, y2};
            }
    }
    qsort(cand, n, sizeof(det_t), by_score);
    int keep = 0;
    for (int i = 0; i < n && keep < max; i++) {
        int ok = 1;
        for (int j = 0; j < keep && ok; j++)
            if (same_object(&out[j], &cand[i], iou)) ok = 0;
        if (ok) out[keep++] = cand[i];
    }
    return keep;
}

void normalize_text(char *s)
{
    for (; *s; s++) {
        char c = *s;
        if (c >= 'A' && c <= 'Z') *s = c - 'A' + 'a';
        else if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) *s = ' ';
    }
}

void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN])
{
    int n = 0;
    memset(ids, 0, SEQ_LEN * sizeof(int32_t));
    while (*norm && n < SEQ_LEN) {
        while (*norm == ' ') norm++;
        size_t len = strcspn(norm, " ");
        if (!len) break;
        int id = 1;
        for (int k = 0; k < nv; k++)
            if (strlen(vocab[k]) == len && !memcmp(vocab[k], norm, len)) { id = k + 2; break; }
        ids[n++] = id;
        norm += len;
    }
}

static int has_word(const char *norm, const char *w)
{
    size_t len = strlen(w);
    for (const char *p = norm; (p = strstr(p, w)); p++)
        if ((p == norm || p[-1] == ' ') && (p[len] == ' ' || p[len] == 0)) return 1;
    return 0;
}

static int find_class(const char *norm)
{
    for (int c = 0; c < NUM_CLASSES; c++)
        for (int k = 0; k < 4 && KW[c][k]; k++)
            if (has_word(norm, KW[c][k])) return c;
    return -1;
}

void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz)
{
    const char *name = INTENT_NAMES[intent];
    if (!strcmp(name, "OUT_OF_SCOPE")) {
        snprintf(out, sz, "Câu hỏi nằm ngoài phạm vi.");
        return;
    }
    if (!strcmp(name, "LIST")) {
        int seen[NUM_CLASSES] = {0}, k = 0;
        for (int i = 0; i < n; i++)
            if (d[i].score >= LIST_THR) k += !seen[d[i].cls]++;
        size_t p = snprintf(out, sz, "Có %d loại đối tượng", k);
        const char *sep = ":";
        for (int c = 0; c < NUM_CLASSES && p < sz; c++)
            if (seen[c]) { p += snprintf(out + p, sz - p, "%s %s", sep, VN[c]); sep = ","; }
        if (p < sz) snprintf(out + p, sz - p, ".");
        return;
    }
    int c = find_class(norm_q);
    if (c < 0) {
        snprintf(out, sz, "Không xác định được đối tượng trong câu hỏi.");
        return;
    }
    int cnt = 0, best = -1;
    for (int i = 0; i < n; i++)
        if (d[i].cls == c && d[i].score >= ANSWER_THR_CLASS[c]) { cnt++; if (best < 0) best = i; }   /* d da sort theo score */
    if (!strcmp(name, "COUNT")) {
        snprintf(out, sz, "Có %d %s.", cnt, VN[c]);
    } else if (!strcmp(name, "EXIST")) {
        snprintf(out, sz, cnt ? "Có %s trong ảnh." : "Không có %s trong ảnh.", VN[c]);
    } else if (best < 0) {
        snprintf(out, sz, "Không thấy %s trong ảnh.", VN[c]);
    } else {
        float cx = (d[best].x1 + d[best].x2) / 2;
        snprintf(out, sz, "%s nằm %s.", VN[c], cx < 1.f / 3 ? "bên trái" : cx < 2.f / 3 ? "ở giữa" : "bên phải");
    }
}
