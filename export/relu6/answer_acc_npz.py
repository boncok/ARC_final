# -*- coding: utf-8 -*-
"""Answer-level accuracy vs GT on the 120 labeled val images, same pipeline.

For each model (champion FP32 / ReLU6 e40 / QAT FP32 / QAT int8):
  * per-image, per-class count at the firmware answer-threshold table D
    -> count-exact fraction and MAE vs GT counts
  * box precision/recall at IoU 0.5 with class match
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
sys.path.insert(0, str(ROOT / "export/relu6"))
sys.path.insert(0, str(ROOT / "solution/lib"))

import tflite_common as C
from cmp_qualifier import THR, load_res

OUT = ROOT / "work/q_relu6"
VALDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/images")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def eval_model(tag, r, vnames, gt):
    pairs = exact = 0
    mae = 0.0
    tp = fp = fn = 0
    per_cls_exact = np.zeros(7)
    per_cls_n = np.zeros(7)
    for n in vnames:
        b, s, c = r[n]
        b = b * np.array([320, 240, 320, 240])
        g = gt[n + ".png"]
        gb = np.asarray(g["boxes"], dtype=np.float64).reshape(-1, 4)
        gc = np.asarray(g["cls"], dtype=np.int64)
        for k in range(7):
            pi = int(((c == k) & (s >= THR[k])).sum())
            gi = int((gc == k).sum())
            exact += int(pi == gi)
            mae += abs(pi - gi)
            per_cls_exact[k] += int(pi == gi)
            per_cls_n[k] += 1
            pairs += 1
        used = np.zeros(len(gb), bool)
        order = np.argsort(-s)
        for i in order:
            best, bj = 0.5, -1
            for j in range(len(gb)):
                if used[j] or gc[j] != c[i]:
                    continue
                v = iou(b[i], gb[j])
                if v > best:
                    best, bj = v, j
            if bj >= 0:
                used[bj] = True
                tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    print(f"{tag:10s} count-exact={exact/pairs:.3f} MAE={mae/pairs:.3f} | "
          f"box P={tp/max(tp+fp,1):.3f} R={tp/max(tp+fn,1):.3f} (TP={tp} FP={fp} FN={fn})")
    print("           per-class count-exact:", " ".join(
        f"{k}={per_cls_exact[k]/per_cls_n[k]:.2f}" for k in range(7)))


def main():
    C.load_eval_module()
    vnames = [n[:-4] for n in C.eval_names(120)]
    gt, _ = C.load_gt([n + ".png" for n in vnames])
    import compare_int8_fp32 as H
    H.IMGDIR = VALDIR
    ri = H.run(ROOT / "export/relu6/out/model_int8_rawq.tflite", vnames)
    d = {}
    for n, (b, s, c) in ri.items():
        d[n + "_b"] = b
        d[n + "_s"] = s
        d[n + "_c"] = c
    np.savez(OUT / "cmp_int8raw_val.npz", **d)
    for tag in ("champ", "relu6init", "e40", "qat", "int8raw"):
        r = load_res(OUT / f"cmp_{tag}_val.npz")
        eval_model(tag, r, vnames, gt)


if __name__ == "__main__":
    main()
