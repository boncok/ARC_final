# -*- coding: utf-8 -*-
"""Run one .tflite detector on one image and print detections (int8 or float IO).

Usage:
  python export/relu6/run_image.py --tflite <path> --image data/test/images/img_0151.png \
      --conf 0.3 --iou 0.6
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402

NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.60)
    ap.add_argument("--max-det", type=int, default=1000)
    a = ap.parse_args()

    import tensorflow as tf
    C.load_eval_module()  # puts the official detlib (NMS) on sys.path
    it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))

    im = Image.open(a.image).convert("RGB")
    if im.size != (320, 240):
        im = im.resize((320, 240), Image.BILINEAR)
    img = np.asarray(im, dtype=np.float32) / 255.0

    if ind["dtype"] == np.int8:
        scale, zp = ind["quantization"]
        x = np.clip(np.round(img / scale + zp), -128, 127).astype(np.int8)[None]
    elif ind["dtype"] == np.int16:
        scale, zp = ind["quantization"]
        x = np.clip(np.round(img / scale + zp), -32768, 32767).astype(np.int16)[None]
    else:
        x = img[None].astype(np.float32)
    it.set_tensor(ind["index"], x)
    it.invoke()

    outs = []
    for o in outd:
        y = it.get_tensor(o["index"])
        s, z = o["quantization"]
        if o["dtype"] in (np.int8, np.int16):
            f = (y.astype(np.float32) - z) * s
        else:
            f = y.astype(np.float32)
        outs.append(f.reshape(o["shape"][1:]))

    d = C.decode_outputs(outs, conf=a.conf, iou=a.iou, max_det=a.max_det)
    order = np.argsort(-d["scores"])
    print(f"[IMG] {a.image} | dets>={a.conf}: {len(order)}")
    per = {}
    for i in order:
        c = int(d["cls"][i]); s = float(d["scores"][i]); b = d["boxes"][i]
        per[NAMES[c]] = per.get(NAMES[c], 0) + 1
        print(f"  {NAMES[c]:8s} {s:.3f}  [{b[0]/320:.3f},{b[1]/240:.3f},{b[2]/320:.3f},{b[3]/240:.3f}]")
    print("[IMG] per-class:", per)


if __name__ == "__main__":
    main()
