# -*- coding: utf-8 -*-
"""Count-accuracy of an int8 detector on the clean-val split.

Runs the .tflite, decodes with the firmware recipe (conf, per-class NMS, then the
same-class centre / cross-class duplicate suppression of logic.c) and compares the
per-class counts with the ground-truth label counts.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
CROSS_IOU, DUP_CDIST = 0.50, 0.55


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def same_object(a, b, cls, cls2, iou_thr):
    v = iou(a, b)
    cxa, cya = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    cxb, cyb = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    close = s > 0 and math.hypot(cxa - cxb, cya - cyb) < DUP_CDIST * s
    if cls != cls2:
        return v >= CROSS_IOU or close
    return v >= iou_thr or close


def dedup(d, nms_iou=0.5, img_w=320, img_h=240):
    b, s, c = d["boxes"] / np.array([img_w, img_h, img_w, img_h]), d["scores"], d["cls"]
    keep = []
    for i in range(len(b)):
        if not any(same_object(b[i], b[j], c[i], c[j], nms_iou) for j in keep):
            keep.append(i)
    return b[keep], s[keep], c[keep]


def gt_counts(name):
    p = C.LAB_DIR / (Path(name).stem + ".txt")
    cnt = [0] * len(NAMES)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                cnt[int(line.split()[0])] += 1
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.50)
    a = ap.parse_args()

    import tensorflow as tf
    C.load_eval_module()  # adds the official detlib (NMS) to sys.path
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    names = C.eval_names(a.limit)

    tot = np.zeros(len(NAMES)); correct = np.zeros(len(NAMES)); within1 = np.zeros(len(NAMES))
    n_pred = 0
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
        _, _, cls = dedup(d, a.iou)
        pred = [int((cls == k).sum()) for k in range(len(NAMES))]
        gt = gt_counts(n)
        n_pred += len(cls)
        for k in range(len(NAMES)):
            tot[k] += 1
            correct[k] += int(pred[k] == gt[k])
            within1[k] += int(abs(pred[k] - gt[k]) <= 1)

    print(f"{'class':8s} {'exact':>7s} {'+-1':>7s}")
    for k, nm in enumerate(NAMES):
        print(f"{nm:8s} {correct[k]/tot[k]:7.3f} {within1[k]/tot[k]:7.3f}")
    print(f"overall exact={correct.sum()/tot.sum():.3f} +-1={within1.sum()/tot.sum():.3f} "
          f"pred_boxes/img={n_pred/len(names):.1f}")


if __name__ == "__main__":
    main()
