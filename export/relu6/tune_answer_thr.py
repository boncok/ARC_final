# -*- coding: utf-8 -*-
"""Tune per-class answer thresholds for COUNT/EXIST on the clean-val split.

The display list can stay at CONF; the answer only counts detections of the
queried class whose score passes that class's threshold. Sweeps thresholds and
reports exact-count accuracy.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402
from count_eval import NAMES, dedup, gt_counts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.50)
    a = ap.parse_args()

    import tensorflow as tf
    C.load_eval_module()
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    names = C.eval_names(a.limit)

    dets = []
    for n in names:
        img = C.load_image(n)
        s, z = ind["quantization"]
        x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None]
        it.set_tensor(ind["index"], x)
        it.invoke()
        outs = []
        for o in outd:
            y = it.get_tensor(o["index"])
            qs, qz = o["quantization"]
            outs.append(((y.astype(np.float32) - qz) * qs).reshape(o["shape"][1:]))
        d = C.decode_outputs(outs, conf=a.conf, iou=a.iou, max_det=1000)
        b, sc, cl = dedup(d, a.iou)
        dets.append((sc, cl, np.array(gt_counts(n))))

    grid = np.arange(0.30, 0.76, 0.05)
    best = []
    for k, nm in enumerate(NAMES):
        accs = []
        for t in grid:
            ok = 0
            for sc, cl, gt in dets:
                pred = int(((cl == k) & (sc >= t)).sum())
                ok += int(pred == gt[k])
            accs.append(ok / len(dets))
        j = int(np.argmax(accs))
        best.append(grid[j])
        print(f"{nm:8s} best_thr={grid[j]:.2f} exact={accs[j]:.3f} "
              f"(0.30:{accs[0]:.3f} 0.45:{accs[int((0.45-grid[0])/0.05)]:.3f})")

    # overall with per-class best vs a single 0.45
    ok_best = ok_045 = 0
    for sc, cl, gt in dets:
        pred = np.array([int(((cl == k) & (sc >= best[k])).sum()) for k in range(len(NAMES))])
        pred45 = np.array([int(((cl == k) & (sc >= 0.45)).sum()) for k in range(len(NAMES))])
        ok_best += int((pred == gt).sum())
        ok_045 += int((pred45 == gt).sum())
    n = len(dets) * len(NAMES)
    print(f"overall exact per-class(0.45)={ok_045/n:.3f} per-class(tuned)={ok_best/n:.3f}")
    print("ANSWER_THR =", ", ".join(f"{v:.2f}f" for v in best))


if __name__ == "__main__":
    main()
