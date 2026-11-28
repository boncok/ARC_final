# -*- coding: utf-8 -*-
"""Prepare real-world board test: raw RGB888 320x240 + ASCII question bodies.

Selects COCO-val images with the largest GT boxes per class (real photos of the
5 classes) plus the user's real photo, writes <name>.bin = rgb + question and a
meta.json with GT counts. Result JSONs from the board go to board_out/.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
OUT = ROOT / "work/q_relu6/board_test"
Q = "Trong buc anh nay xuat hien bao nhieu nhom vat the?"
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = ROOT / "work/coco/labels/val"
    chosen = []
    for c in range(5):
        best = []
        for lp in sorted(lab.glob("*.txt")):
            boxes = [l.split() for l in lp.read_text().splitlines() if l.strip()]
            areas = [(float(b[3]) * float(b[4]), lp.stem) for b in boxes if int(float(b[0])) == c]
            if areas:
                best.append(max(areas))
        best.sort(reverse=True)
        for a, stem in best[:2]:
            if stem not in [s for _, s in chosen]:
                chosen.append((a, stem))
    # multi-class image: most classes present
    multi = []
    for lp in sorted(lab.glob("*.txt")):
        cls = {int(float(l.split()[0])) for l in lp.read_text().splitlines() if l.strip()}
        if 5 <= len(cls & set(range(5))):
            multi.append((len(cls & set(range(5))), lp.stem))
    multi.sort(reverse=True)
    if multi:
        chosen.append((0, multi[0][1]))
    meta = {}
    for _, stem in chosen:
        src = ROOT / f"work/coco/images/val/{stem}.jpg"
        im = Image.open(src).convert("RGB").resize((320, 240), Image.BILINEAR)
        rgb = np.asarray(im, dtype=np.uint8).tobytes()
        (OUT / f"{stem}.bin").write_bytes(rgb + Q.encode("ascii"))
        cnt = np.zeros(7, int)
        for line in (lab / f"{stem}.txt").read_text().splitlines():
            if line.strip():
                cnt[int(float(line.split()[0]))] += 1
        meta[stem] = {"gt": cnt.tolist(), "src": str(src).replace("\\", "/")}
        print(f"{stem}: gt={ {NAMES[k]: int(cnt[k]) for k in range(7) if cnt[k]} }")
    # user's own real photo
    im = Image.open(ROOT / "work/q_relu6/real_case.png").convert("RGB").resize((320, 240), Image.BILINEAR)
    (OUT / "real_case.bin").write_bytes(np.asarray(im, dtype=np.uint8).tobytes() + Q.encode("ascii"))
    meta["real_case"] = {"gt": None, "src": "work/q_relu6/real_case.png"}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("bodies:", len(list(OUT.glob("*.bin"))))


if __name__ == "__main__":
    main()
