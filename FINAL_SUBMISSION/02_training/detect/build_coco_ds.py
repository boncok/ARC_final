# -*- coding: utf-8 -*-
"""Convert COCO val2017 (real-world photos) to YOLO labels for our 5 COCO classes.

Classes: bottle(44)->0, cup(47)->1, cell phone(67)->2, book(73)->3, mouse(64)->4.
box/toy_car have no COCO class and stay covered by ds_local only.
Output: work/coco/images/{train,val} + labels, 10% of target images held out for
real-domain evaluation; images without any target class become background
negatives (empty label) for train, capped.
"""
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COCO = ROOT / "work/coco"
SRC = COCO / "val2017"
ANN = COCO / "annotations/instances_val2017.json"
MAP = {44: 0, 47: 1, 67: 2, 73: 3, 64: 4}
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def main():
    data = json.loads(ANN.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}
    per_img = {}
    for a in data["annotations"]:
        if a["iscrowd"] or a["category_id"] not in MAP:
            continue
        x, y, w, h = a["bbox"]
        if w < 2 or h < 2:
            continue
        per_img.setdefault(a["image_id"], []).append((MAP[a["category_id"]], x, y, w, h))

    for sub in ("train", "val"):
        (COCO / "images" / sub).mkdir(parents=True, exist_ok=True)
        (COCO / "labels" / sub).mkdir(parents=True, exist_ok=True)

    target = sorted(per_img)
    rng = random.Random(0)
    rng.shuffle(target)
    n_val = max(1, len(target) // 10)
    val_ids, train_ids = set(target[:n_val]), set(target[n_val:])

    # background negatives: images with no target class, capped
    others = [i for i in imgs if i not in per_img]
    rng.shuffle(others)
    neg_ids = set(others[:600])

    def write_one(iid, sub):
        im = imgs[iid]
        w, h = float(im["width"]), float(im["height"])
        lines = []
        for c, x, y, bw, bh in per_img.get(iid, []):
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lx1, ly1 = max(0.0, cx - bw / 2 / w), max(0.0, cy - bh / 2 / h)
            lx2, ly2 = min(1.0, cx + bw / 2 / w), min(1.0, cy + bh / 2 / h)
            if lx2 - lx1 < 1e-3 or ly2 - ly1 < 1e-3:
                continue
            lines.append(f"{c} {(lx1+lx2)/2:.6f} {(ly1+ly2)/2:.6f} {lx2-lx1:.6f} {ly2-ly1:.6f}")
        stem = Path(im["file_name"]).stem
        shutil.copy2(SRC / im["file_name"], COCO / "images" / sub / f"coco_{stem}.jpg")
        (COCO / "labels" / sub / f"coco_{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    for iid in sorted(train_ids):
        write_one(iid, "train")
    for iid in sorted(val_ids):
        write_one(iid, "val")
    for iid in sorted(neg_ids):
        write_one(iid, "train")

    counts = {NAMES[k]: 0 for k in MAP.values()}
    for iid in per_img:
        if iid in train_ids:
            for c, *_ in per_img[iid]:
                counts[NAMES[c]] += 1
    print(f"[coco] target imgs={len(target)} train={len(train_ids)} val={len(val_ids)} neg={len(neg_ids)}")
    print(f"[coco] train boxes: {counts}")


if __name__ == "__main__":
    main()
