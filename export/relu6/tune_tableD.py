# -*- coding: utf-8 -*-
"""Tune per-class answer thresholds on 320 labeled val images with 2-fold CV.

Split A = images 120..319 (200), split B = images 0..119 (120, the benchmark).
Tunes on one split, evaluates on the other, to judge generalization.
Predictions: work/q_relu6/cmp_int8raw_val320.npz (deployed int8, firmware dedup).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
sys.path.insert(0, str(ROOT / "export/relu6"))
sys.path.insert(0, str(ROOT / "solution/lib"))

import tflite_common as C
from cmp_qualifier import load_res

D = np.array([0.30, 0.35, 0.45, 0.30, 0.35, 0.30, 0.40])
GRID = np.round(np.arange(0.10, 0.7001, 0.025), 3)


def counts(r, names):
    """per image [7] predicted counts at threshold vector thr"""
    out = {}
    for n in names:
        b, s, c = r[n]
        out[n] = (s, c)
    return out


def exact_for_thr(pred, gt, names, k, thr):
    hit = 0
    for n in names:
        s, c = pred[n]
        pi = int(((c == k) & (s >= thr)).sum())
        if pi == gt[n][k]:
            hit += 1
    return hit


def tune(pred, gt, names):
    thr = np.zeros(7)
    for k in range(7):
        scores = np.array([exact_for_thr(pred, gt, names, k, t) for t in GRID])
        best = scores.max()
        good = GRID[scores >= best - 1]  # tolerate 1 image
        # midpoint of the largest contiguous plateau
        runs, cur = [], [good[0]]
        for t in good[1:]:
            if abs(t - cur[-1] - 0.025) < 1e-6:
                cur.append(t)
            else:
                runs.append(cur)
                cur = [t]
        runs.append(cur)
        run = max(runs, key=len)
        thr[k] = float(np.round(np.median(run), 3))
    return thr


def evaluate(pred, gt, names, thr, tag):
    pairs = ex = 0
    per = np.zeros(7)
    for n in names:
        s, c = pred[n]
        for k in range(7):
            pi = int(((c == k) & (s >= thr[k])).sum())
            ex += int(pi == gt[n][k])
            per[k] += int(pi == gt[n][k])
            pairs += 1
    print(f"{tag}: exact={ex/pairs:.3f} | " + " ".join(f"{k}={per[k]/len(names):.2f}" for k in range(7)))
    return ex / pairs


def main():
    C.load_eval_module()
    all_names = [n[:-4] for n in C.eval_names(0)]
    gt_d, _ = C.load_gt([n + ".png" for n in all_names])
    r = load_res(ROOT / "work/q_relu6/cmp_int8raw_val320.npz")
    pred = counts(r, all_names)

    def gtc(n):
        g = gt_d[n + ".png"]
        gb = np.asarray(g["cls"], dtype=np.int64).reshape(-1)
        return np.bincount(gb, minlength=7)

    gt = {n: gtc(n) for n in all_names}

    B = all_names[:120]
    A = all_names[120:]
    print(f"val_clean total={len(all_names)} | A(tune)={len(A)} B(benchmark)={len(B)}")
    evaluate(pred, gt, B, D, "tableD on B")
    evaluate(pred, gt, A, D, "tableD on A")

    thrA = tune(pred, gt, A)
    print("tuned on A:", thrA.tolist())
    evaluate(pred, gt, A, thrA, "thrA on A (fit)")
    evaluate(pred, gt, B, thrA, "thrA on B (held-out)")

    thrB = tune(pred, gt, B)
    print("tuned on B:", thrB.tolist())
    evaluate(pred, gt, B, thrB, "thrB on B (fit)")
    evaluate(pred, gt, A, thrB, "thrB on A (held-out)")


if __name__ == "__main__":
    main()
