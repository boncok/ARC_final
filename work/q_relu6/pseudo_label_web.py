# -*- coding: utf-8 -*-
"""Pseudo-label web images with YOLO-World, resize to 320x240, split train/val."""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
for p in ("work", "solution/lib"):
    sys.path.insert(0, str(ROOT / p))
import xpu_patch  # noqa: F401, E402

from ultralytics import YOLO  # noqa: E402

CLASS_MAP = {"cardboard box": 5, "toy car": 6, "bottle": 0}
OUT = ROOT / "work/webdata/ds"
CONF = 0.30


def main():
    sets = ["cardboard_box", "moving_boxes", "cardboard_carton", "parcel_box", "toy_car", "bottle_on_table"]
    files = []
    for s in sets:
        files += sorted((ROOT / "work/webdata/commons" / s).glob("*.jpg"))
    hf = sorted((ROOT / "work/webdata/toycar").glob("*.jpg"))
    rng = random.Random(0)
    rng.shuffle(files)
    n_val = max(1, len(files) // 5)
    val_set = set(files[:n_val])
    m = YOLO("yolov8s-worldv2.pt")
    m.set_classes(list(CLASS_MAP))
    names = m.names
    print("prompts:", names)

    stats = {"train": 0, "val": 0, "boxes": 0}
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    for p in files:
        split = "val" if p in val_set else "train"
        r = m.predict(str(p), conf=CONF, iou=0.5, imgsz=640, verbose=False)[0]
        im = Image.open(p).convert("RGB")
        w, h = im.size
        lines = []
        for b in r.boxes:
            k = CLASS_MAP.get(names[int(b.cls)])
            if k is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            x1, x2 = max(0.0, x1 / w), min(1.0, x2 / w)
            y1, y2 = max(0.0, y1 / h), min(1.0, y2 / h)
            if x2 - x1 < 0.01 or y2 - y1 < 0.01:
                continue
            lines.append(f"{k} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
        if not lines:
            continue
        out_im = im.resize((320, 240), Image.BILINEAR)
        stem = f"web_{p.parent.name}_{p.stem}"
        out_im.save(OUT / "images" / split / (stem + ".jpg"), quality=95)
        (OUT / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[split] += 1
        stats["boxes"] += len(lines)

    for p in hf:
        lp = p.with_suffix(".txt")
        if not lp.exists():
            continue
        lines = lp.read_text().splitlines()
        if not lines:
            continue
        im = Image.open(p).convert("RGB").resize((320, 240), Image.BILINEAR)
        stem = f"hftoy_{p.stem}"
        im.save(OUT / "images/train" / (stem + ".jpg"), quality=95)
        (OUT / "labels/train" / (stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["train"] += 1
        stats["boxes"] += len(lines)
    print(stats)


if __name__ == "__main__":
    main()
