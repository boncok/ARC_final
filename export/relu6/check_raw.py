# -*- coding: utf-8 -*-
"""Sanity: raw-DPL decode vs baked decode on the same FP32/int8 model."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "export")); sys.path.insert(0, str(ROOT / "export/relu6"))
import tflite_common as C
from raw_decode import decode_raw_outputs
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def run(path, img, raw):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path), num_threads=1); it.allocate_tensors()
    ind = it.get_input_details()[0]; outd = it.get_output_details()
    s, z = ind["quantization"]
    x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None] if ind["dtype"] == np.int8 else img[None].astype(np.float32)
    it.set_tensor(ind["index"], x); it.invoke()
    outs = []
    for o in outd:
        y = it.get_tensor(o["index"]); qs, qz = o["quantization"]
        f = (y.astype(np.float32) - qz) * qs if o["dtype"] in (np.int8, np.int16) else y.astype(np.float32)
        outs.append(f.reshape(o["shape"][1:]))
    if raw:
        return decode_raw_outputs(outs, conf=0.2, iou=0.5)
    return C.decode_outputs(outs, conf=0.2, iou=0.5)


def main():
    import detlib  # noqa: F401
    for name in sys.argv[1:] or ["img_1542", "img_1579"]:
        im = Image.open(Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/test/images") / f"{name}.png").convert("RGB")
        img = np.asarray(im, dtype=np.float32) / 255.0
        bf = run(ROOT / "export/relu6/out/model_float32_relu6e40.tflite", img, raw=False)
        rf = run(ROOT / "export/relu6/out/model_float32_rawq.tflite", img, raw=True)
        bi = run(ROOT / "export/relu6/out/model_int8_relu6e40.tflite", img, raw=False)
        ri = run(ROOT / "export/relu6/out/model_int8_rawq.tflite", img, raw=True)
        for tag, d in [("baked_fp32", bf), ("raw_fp32", rf), ("baked_int8", bi), ("raw_int8", ri)]:
            cnt = {NAMES[k]: int((d["cls"] == k).sum()) for k in range(7)}
            top = sorted(zip(d["scores"], d["cls"]), reverse=True)[:6]
            print(f"{name} {tag:10s} n={len(d['scores']):2d} {cnt}")
            print("   top:", ", ".join(f"{NAMES[c]} {s:.3f}" for s, c in top))


if __name__ == "__main__":
    main()
