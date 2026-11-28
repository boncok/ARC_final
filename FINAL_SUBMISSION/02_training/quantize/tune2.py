# -*- coding: utf-8 -*-
"""Per-class answer-threshold tuner (parameterised): python tune2.py <npz> [split]"""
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
SPLIT_EXT = {"val320": ".png", "web": ".jpg", "synth3": ".jpg", "val": ".png"}


def counts(r, names):
    return {n: r[n] for n in names}


def exact_for_thr(pred, gt, names, k, thr):
    hit = 0
    for n in names:
        s, c = pred[n][1], pred[n][2]
        pi = int(((c == k) & (s >= thr)).sum())
        if pi == gt[n][k]:
            hit += 1
    return hit


def tune(pred, gt, names):
    thr = np.zeros(7)
    for k in range(7):
        scores = np.array([exact_for_thr(pred, gt, names, k, t) for t in GRID])
        best = scores.max()
        good = GRID[scores >= best - 1]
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
        s, c = pred[n][1], pred[n][2]
        for k in range(7):
            pi = int(((c == k) & (s >= thr[k])).sum())
            ex += int(pi == gt[n][k])
            per[k] += int(pi == gt[n][k])
            pairs += 1
    print(f"{tag}: exact={ex/pairs:.3f} | " + " ".join(f"{k}={per[k]/len(names):.2f}" for k in range(7)))
    return ex / pairs


def main():
    npz = ROOT / sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "val320"
    ext = SPLIT_EXT.get(split, ".png")
    C.load_eval_module()
    all_names = [n[:-4] for n in C.eval_names(0)]
    gt_d, _ = C.load_gt([n + ext for n in all_names])
    r = load_res(npz)
    pred = counts(r, all_names)

    def gtc(n):
        g = gt_d[n + ext]
        gb = np.asarray(g["cls"], dtype=np.int64).reshape(-1)
        return np.bincount(gb, minlength=7)

    gt = {n: gtc(n) for n in all_names}
    print(f"{npz.name} split={split} n={len(all_names)}")
    evaluate(pred, gt, all_names, D, "tableD(all)")
    if split == "val320":
        B, A = all_names[:120], all_names[120:]
        thrA = tune(pred, gt, A)
        print("tunedA:", np.round(thrA, 3).tolist())
        evaluate(pred, gt, B, thrA, "thrA on B held-out")
        thrB = tune(pred, gt, B)
        print("tunedB:", np.round(thrB, 3).tolist())
        evaluate(pred, gt, A, thrB, "thrB on A held-out")
    thrAll = tune(pred, gt, all_names)
    print("tunedALL:", np.round(thrAll, 3).tolist())
    evaluate(pred, gt, all_names, thrAll, "tunedALL on all (fit)")


if __name__ == "__main__":
    main()
