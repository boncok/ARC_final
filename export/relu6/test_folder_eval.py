# -*- coding: utf-8 -*-
"""Batch-evaluate an int8 detector on the test folder against its FP32 twin.

For every image:
  * int8 + firmware recipe (conf, per-class NMS, cross-class/centre dedup);
  * FP32 onnx (same weights) with the same recipe as pseudo-reference;
  * per-class counts, box matching (IoU>=0.5): same-class match, class mismatch,
    int8-only, fp32-only; remaining cross-class overlaps in the int8 list.
Writes a summary + the worst images.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


CROSS_IOU, DUP_CDIST = 0.85, 0.50


def same_object(a, b, ca, cb, iou_thr):
    v = iou(a, b)
    cxa, cya = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    cxb, cyb = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    close = s > 0 and math.hypot(cxa - cxb, cya - cyb) < DUP_CDIST * s
    if ca != cb:
        return v >= CROSS_IOU or close
    return v >= iou_thr or close


def dedup(b, s, c, iou_thr):
    keep = []
    for i in range(len(b)):
        if not any(same_object(b[i], b[j], c[i], c[j], iou_thr) for j in keep):
            keep.append(i)
    return b[keep], s[keep], c[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgs", default=str(ROOT / "data/test/images"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--cross", type=float, default=0.85)
    ap.add_argument("--dup", type=float, default=0.50)
    ap.add_argument("--out", default="export/relu6/test_folder_eval.json")
    a = ap.parse_args()

    global CROSS_IOU, DUP_CDIST
    CROSS_IOU, DUP_CDIST = a.cross, a.dup
    import tensorflow as tf
    import onnxruntime as ort

    C.load_eval_module()
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    files = sorted(Path(a.imgs).glob("*.png")) + sorted(Path(a.imgs).glob("*.jpg"))
    if a.limit:
        files = files[: a.limit]

    rows = []
    t8 = tf32 = 0.0
    sums = dict(n8=0, n32=0, match=0, cls_mis=0, only8=0, only32=0, xover=0, zero=0)
    per_class_exact = np.zeros(len(NAMES))
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB").resize((320, 240), Image.BILINEAR)
        img = np.asarray(im, dtype=np.float32) / 255.0

        t0 = time.time()
        s, z = ind["quantization"]
        x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None]
        it.set_tensor(ind["index"], x)
        it.invoke()
        outs = []
        for o in outd:
            y = it.get_tensor(o["index"])
            qs, qz = o["quantization"]
            outs.append(((y.astype(np.float32) - qz) * qs).reshape(o["shape"][1:]))
        d8 = C.decode_outputs(outs, conf=a.conf, iou=a.iou, max_det=1000)
        b8, s8, c8 = dedup(d8["boxes"] / np.array([320, 240, 320, 240]), d8["scores"], d8["cls"], a.iou)
        t8 += time.time() - t0

        t0 = time.time()
        x32 = img.transpose(2, 0, 1)[None]
        o32 = sess.run(None, {iname: x32})
        d32 = C.decode_outputs(o32, conf=a.conf, iou=a.iou, max_det=1000)
        b32, s32, c32 = dedup(d32["boxes"] / np.array([320, 240, 320, 240]), d32["scores"], d32["cls"], a.iou)
        tf32 += time.time() - t0

        # matching int8 -> fp32
        match = cls_mis = 0
        used = set()
        for i in range(len(b8)):
            best, bj = 0.0, -1
            for j in range(len(b32)):
                v = iou(b8[i], b32[j])
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                used.add(bj)
                if c8[i] == c32[bj]:
                    match += 1
                else:
                    cls_mis += 1
        only8 = len(b8) - match - cls_mis
        only32 = len(b32) - len(used)

        # remaining cross-class overlaps in int8 list
        xov = sum(1 for i in range(len(b8)) for j in range(i + 1, len(b8))
                  if c8[i] != c8[j] and iou(b8[i], b8[j]) >= 0.3)

        cnt8 = [int((c8 == q).sum()) for q in range(len(NAMES))]
        cnt32 = [int((c32 == q).sum()) for q in range(len(NAMES))]
        per_class_exact += np.array([cnt8[q] == cnt32[q] for q in range(len(NAMES))])
        sums["n8"] += len(b8); sums["n32"] += len(b32)
        sums["match"] += match; sums["cls_mis"] += cls_mis
        sums["only8"] += only8; sums["only32"] += only32
        sums["xover"] += xov; sums["zero"] += int(len(b8) == 0)
        rows.append(dict(name=f.name, n8=len(b8), n32=len(b32), match=match,
                         cls_mis=cls_mis, only8=only8, only32=only32, xover=xov))
        if (k + 1) % 500 == 0:
            print(f"[T] {k+1}/{len(files)}", flush=True)

    n = len(files)
    summary = {
        "images": n, "conf": a.conf, "iou": a.iou,
        "boxes_per_img_int8": sums["n8"] / n, "boxes_per_img_fp32": sums["n32"] / n,
        "zero_det_images": sums["zero"],
        "match_same_class": sums["match"], "class_mismatch": sums["cls_mis"],
        "int8_only": sums["only8"], "fp32_only": sums["only32"],
        "cross_class_overlaps": sums["xover"],
        "per_class_count_exact_vs_fp32": {NAMES[q]: round(float(per_class_exact[q] / n), 3) for q in range(len(NAMES))},
        "ms_per_img_int8": 1000 * t8 / n, "ms_per_img_fp32": 1000 * tf32 / n,
    }
    print(json.dumps(summary, indent=2))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (-r["xover"], -r["cls_mis"], -r["only8"]))
    out.write_text(json.dumps({"summary": summary, "worst": rows[:40]}, indent=1))


if __name__ == "__main__":
    main()
