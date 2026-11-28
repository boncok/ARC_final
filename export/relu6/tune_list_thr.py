# -*- coding: utf-8 -*-
"""Tune the LIST (distinct-class presence) threshold on clean-val.

For each image compares the set of classes present in GT with the set of classes
whose best detection score passes t. Reports exact-set accuracy and mean set error.
"""
import argparse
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
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.50)
    a = ap.parse_args()

    import tensorflow as tf
    C.load_eval_module()
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    names = C.eval_names(a.limit)

    rows = []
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
        _, sc, cl = dedup(d, a.iou)
        gt = np.array(gt_counts(n)) > 0
        rows.append((sc, cl, gt))

    print(f"{'t':>5s} {'exact_set':>9s} {'mean_err':>9s} {'miss':>5s} {'extra':>5s}")
    for t in np.arange(0.20, 0.56, 0.05):
        exact = err = miss = extra = 0
        for sc, cl, gt in rows:
            pred = np.array([((cl == k) & (sc >= t)).any() for k in range(len(NAMES))])
            exact += int((pred == gt).all())
            err += int((pred ^ gt).sum())
            miss += int((gt & ~pred).sum())
            extra += int((~gt & pred).sum())
        n = len(rows)
        print(f"{t:5.2f} {exact/n:9.3f} {err/n:9.2f} {miss/n:8.2f} {extra/n:8.2f}")


if __name__ == "__main__":
    main()
