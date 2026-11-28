/* Host probe cho decode_raw: doc 3 muc int8 tu file va in dets.
 * usage: raw_probe conf iou H1 W1 cls_s1 cls_z1 dfl_s1 dfl_z1 f1c f1d ... (3 muc)
 */
#include <stdio.h>
#include <stdlib.h>
#include "logic.h"
#define DET_LEVELS 3

static int8_t *rd(const char *p, int n) {
    int8_t *b = malloc((size_t)n);
    FILE *f = fopen(p, "rb");
    if (!f || fread(b, 1, (size_t)n, f) != (size_t)n) { perror(p); exit(2); }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc != 3 + DET_LEVELS * 8) { fprintf(stderr, "args\n"); return 2; }
    float conf = atof(argv[1]), iou = atof(argv[2]);
    raw_level_t lv[DET_LEVELS];
    int a = 3;
    for (int i = 0; i < DET_LEVELS; i++) {
        lv[i].H = atoi(argv[a]); lv[i].W = atoi(argv[a+1]);
        lv[i].cls_scale = atof(argv[a+2]); lv[i].cls_zp = atoi(argv[a+3]);
        lv[i].dfl_scale = atof(argv[a+4]); lv[i].dfl_zp = atoi(argv[a+5]);
        lv[i].cls = rd(argv[a+6], lv[i].H * lv[i].W * NUM_CLASSES);
        lv[i].dfl = rd(argv[a+7], lv[i].H * lv[i].W * 4 * DFL_BINS);
        lv[i].sx = 320.f / lv[i].W;
        lv[i].sy = 256.f / lv[i].H;
        lv[i].img_w = 320.f; lv[i].img_h = 240.f; lv[i].pad = 8.f;
        a += 8;
    }
    static det_t out[100], cand[4096];
    int n = decode_raw(lv, DET_LEVELS, conf, iou, out, 100, cand, 4096);
    printf("n=%d\n", n);
    for (int i = 0; i < n; i++)
        printf("%d %.4f %.5f %.5f %.5f %.5f\n", out[i].cls, out[i].score,
               out[i].x1, out[i].y1, out[i].x2, out[i].y2);
    return 0;
}
