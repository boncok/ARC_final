# -*- coding: utf-8 -*-
"""Run int8/float raw-DPL tflite on one image, print detections (top-k)."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in ("export", "export/relu6", "solution/lib", "work"):
    sys.path.insert(0, str(ROOT / p))
import tflite_common as C  # noqa: E402

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
THR = np.array([0.30, 0.35, 0.45, 0.30, 0.35, 0.30, 0.40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--topk", type=int, default=15)
    a = ap.parse_args()
    import tensorflow as tf
    C.load_eval_module()
    from raw_decode import decode_raw_outputs
    from count_eval import dedup

    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    im = Image.open(a.image).convert("RGB")
    if im.size != (320, 240):
        im = im.resize((320, 240), Image.BILINEAR)
    img = np.asarray(im, dtype=np.float32) / 255.0
    if ind["dtype"] == np.int8:
        s, z = ind["quantization"]
        x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None]
    else:
        x = img[None].astype(np.float32)
    it.set_tensor(ind["index"], x)
    it.invoke()
    outs = []
    for o in outd:
        y = it.get_tensor(o["index"])
        qs, qz = o["quantization"]
        f = (y.astype(np.float32) - qz) * qs if o["dtype"] in (np.int8, np.int16) else y.astype(np.float32)
        outs.append(f.reshape(o["shape"][1:]))
    if len(outs) == 6:
        d = decode_raw_outputs(outs, conf=0.20, iou=0.50)
    else:
        d = C.decode_outputs(outs, conf=0.20, iou=0.50, max_det=1000)
    b, s, c = dedup(d, 0.50)
    o = np.argsort(-s)
    print(f"[IMG] {a.image} | dets(conf>=0.20, dedup): {len(o)}")
    counts = np.zeros(7, int)
    for i in o[: a.topk]:
        k = int(c[i])
        print(f"  {NAMES[k]:8s} {s[i]:.3f}  [{b[i][0]*320:.0f},{b[i][1]*240:.0f},{b[i][2]*320:.0f},{b[i][3]*240:.0f}]")
    for i in o:
        if s[i] >= THR[int(c[i])]:
            counts[int(c[i])] += 1
    print("[IMG] answer counts (table D):", {NAMES[k]: int(counts[k]) for k in range(7) if counts[k]})


if __name__ == "__main__":
    main()
