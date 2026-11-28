/* host test: decode_levels() cua firmware chay tren du lieu that (level tensors float32) */
#include <stdio.h>
#include <stdlib.h>
#include "logic.h"

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s levels.bin dets.bin [conf iou max]\n", argv[0]); return 2; }
    float conf = argc > 3 ? (float)atof(argv[3]) : 0.0005f;
    float iou = argc > 4 ? (float)atof(argv[4]) : 0.65f;
    int maxd = argc > 5 ? atoi(argv[5]) : 100;
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("open in"); return 1; }
    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("open out"); return 1; }
    int nimg = 0;
    if (fread(&nimg, sizeof(int), 1, fi) != 1) return 1;
    det_t *det = (det_t *)malloc(sizeof(det_t) * (size_t)maxd);
    printf("nimg=%d conf=%.5f iou=%.2f max=%d\n", nimg, conf, iou, maxd);
    for (int i = 0; i < nimg; i++) {
        int nl = 0;
        if (fread(&nl, sizeof(int), 1, fi) != 1) return 1;
        float *buf[8];
        const float *lv[8];
        int hs[8], ws[8];
        long tot = 0;
        for (int l = 0; l < nl; l++) {
            int h, w;
            if (fread(&h, sizeof(int), 1, fi) != 1) return 1;
            if (fread(&w, sizeof(int), 1, fi) != 1) return 1;
            hs[l] = h; ws[l] = w;
            long n = (long)h * w * DET_CHANNELS;
            buf[l] = (float *)malloc(sizeof(float) * (size_t)n);
            if (fread(buf[l], sizeof(float), (size_t)n, fi) != (size_t)n) { fprintf(stderr, "short read\n"); return 1; }
            lv[l] = buf[l];
            tot += n;
        }
        int nd = decode_levels(lv, hs, ws, nl, conf, iou, det, maxd);
        fwrite(&nd, sizeof(int), 1, fo);
        for (int k = 0; k < nd; k++) {
            fwrite(&det[k].cls, sizeof(int), 1, fo);
            fwrite(&det[k].score, sizeof(float), 1, fo);
            fwrite(&det[k].x1, sizeof(float), 1, fo);
            fwrite(&det[k].y1, sizeof(float), 1, fo);
            fwrite(&det[k].x2, sizeof(float), 1, fo);
            fwrite(&det[k].y2, sizeof(float), 1, fo);
        }
        for (int l = 0; l < nl; l++) free(buf[l]);
        (void)tot;
    }
    fclose(fi); fclose(fo); free(det);
    printf("done\n");
    return 0;
}
