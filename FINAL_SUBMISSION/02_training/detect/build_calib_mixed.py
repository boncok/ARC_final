# -*- coding: utf-8 -*-
"""Mixed-domain calibration set for int8 export: ds_local + COCO train images."""
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
COCO = ROOT / "01_dataset/coco/images/train"
N_DOM = 150
N_COCO = 150


def load(p):
    im = Image.open(p).convert("RGB")
    if im.size != (320, 240):
        im = im.resize((320, 240), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def main():
    base = np.load(ROOT / "export/out/calib_250.npy")
    rng = random.Random(0)
    idx = list(range(len(base)))
    rng.shuffle(idx)
    dom = base[sorted(idx[:N_DOM])]
    coco = sorted(COCO.glob("*.jpg"))
    rng.shuffle(coco)
    arr = np.stack([load(p) for p in coco[:N_COCO]])
    out = np.concatenate([dom, arr], axis=0)
    path = ROOT / "export/out/calib_mixed300.npy"
    np.save(path, out)
    print("calib mixed saved", path, out.shape, out.dtype, out.nbytes)


if __name__ == "__main__":
    main()
