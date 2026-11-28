# -*- coding: utf-8 -*-
"""Build a real-domain training set from COCO train2017 (5 classes) via selective zip extraction.

Classes: bottle(44)->0, cup(47)->1, cell phone(67)->2, book(73)->3, mouse(64)->4.
Output: work/coco_train/{images,labels}/train + list.txt (absolute paths).
"""
import os
import json
import random
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
COCO = ROOT / "work/coco"
OUT = ROOT / "work/coco_train"
MAP = {44: 0, 47: 1, 67: 2, 73: 3, 64: 4}
N_TRAIN = 10000
N_NEG = 600
SEED = 0


def main():
    data = json.loads((COCO / "annotations/instances_train2017.json").read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in data["images"]}
    per_img = {}
    for a in data["annotations"]:
        if a["iscrowd"] or a["category_id"] not in MAP:
            continue
        x, y, w, h = a["bbox"]
        if w < 2 or h < 2:
            continue
        per_img.setdefault(a["image_id"], []).append((MAP[a["category_id"]], x, y, w, h))
    target = sorted(per_img)
    others = sorted(set(imgs) - set(per_img))
    rng = random.Random(SEED)
    rng.shuffle(target)
    rng.shuffle(others)
    sel = target[:N_TRAIN]
    neg = others[:N_NEG]
    chosen = sel + neg
    print(f"target={len(target)} sel={len(sel)} neg={len(neg)}")

    idir = OUT / "images/train"
    ldir = OUT / "labels/train"
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    paths = []
    zf = zipfile.ZipFile(COCO / "train2017.zip")
    names = set(zf.namelist())
    counts = [0] * 7
    for i, iid in enumerate(chosen):
        im = imgs[iid]
        fn = im["file_name"]
        member = f"train2017/{fn}"
        if member not in names:
            print("MISS", member)
            continue
        w, h = float(im["width"]), float(im["height"])
        lines = []
        for c, x, y, bw, bh in per_img.get(iid, []):
            x1, y1 = max(0.0, x / w), max(0.0, y / h)
            x2, y2 = min(1.0, (x + bw) / w), min(1.0, (y + bh) / h)
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                continue
            lines.append(f"{c} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
            counts[c] += 1
        stem = f"cocot_{Path(fn).stem}"
        dst = idir / (stem + ".jpg")
        with zf.open(member) as src:
            im = Image.open(src).convert("RGB")
            if im.size != (320, 240):
                im = im.resize((320, 240), Image.BILINEAR)
            im.save(dst, quality=95)
        (ldir / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        paths.append(str(dst).replace("\\", "/"))
        if (i + 1) % 2000 == 0:
            print(f"extracted {i+1}/{len(chosen)}", flush=True)
    (OUT / "list.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    print("boxes per class:", {k: counts[k] for k in MAP.values()})
    print("images written:", len(paths))


if __name__ == "__main__":
    main()
