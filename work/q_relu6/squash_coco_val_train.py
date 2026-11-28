# -*- coding: utf-8 -*-
"""Create 320x240 copies of the COCO val2017 train images (labels unchanged)."""
from pathlib import Path

from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
SRC = ROOT / "work/coco/images/train"
DST = ROOT / "work/coco/images/train_sq"


def main():
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.jpg"))
    for i, p in enumerate(files):
        im = Image.open(p).convert("RGB")
        if im.size != (320, 240):
            im = im.resize((320, 240), Image.BILINEAR)
        im.save(DST / p.name, quality=95)
        if (i + 1) % 500 == 0:
            print(i + 1, "/", len(files), flush=True)
    print("done", len(files))


if __name__ == "__main__":
    main()
