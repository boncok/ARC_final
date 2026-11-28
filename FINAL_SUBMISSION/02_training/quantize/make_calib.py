#!/usr/bin/env python
"""Build representative dataset for int8 PTQ (stage B).

Images are native 320x240 RGB (the 8+8 row pad to 256x320 is baked INTO the
exported graph, so calibration feeds the unpadded frame).  Output: float32
NHWC [N,240,320,3] in [0,1].
"""
import argparse, os, sys
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2], random
import numpy as np
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", default=str(_ROOT / "01_dataset/ds_local/images"))
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--out", default=str(_ROOT / "02_training/quantize/calib/calib_250.npy"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    names = sorted(os.listdir(a.imgs))
    names = [n for n in names if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    random.Random(a.seed).shuffle(names)
    names = names[: a.n]
    arr = np.zeros((len(names), 240, 320, 3), dtype=np.float32)
    for i, n in enumerate(names):
        im = Image.open(os.path.join(a.imgs, n)).convert("RGB")
        if im.size != (320, 240):
            im = im.resize((320, 240), Image.BILINEAR)
        arr[i] = np.asarray(im, dtype=np.float32) / 255.0
    np.save(a.out, arr)
    with open(a.out + ".names.txt", "w") as f:
        f.write("\n".join(names))
    print("calib saved", a.out, arr.shape, arr.dtype, "bytes", arr.nbytes)

if __name__ == "__main__":
    main()
