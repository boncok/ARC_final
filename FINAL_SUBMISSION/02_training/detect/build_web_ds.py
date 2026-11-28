# -*- coding: utf-8 -*-
"""Build web+negatives dataset for the targeted fine-tune.

- 2500 COCO train2017 images WITHOUT our 5 classes -> empty labels (squashed 320x240)
- user's two failure photos -> empty labels
- web positives duplicated x4 (box / toy car are rare)
Output: work/webdata/ds/{images,labels}/train|val + neg list, and train list.
"""
import os
import json
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
COCO = ROOT / "work/coco"
DS = ROOT / "work/webdata/ds"
MAP = {44: 0, 47: 1, 67: 2, 73: 3, 64: 4}
N_NEG = 2500
DUP = 4


def main():
    data = json.loads((COCO / "annotations/instances_train2017.json").read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in data["images"]}
    has = {a["image_id"] for a in data["annotations"] if a["category_id"] in MAP}
    neg_ids = sorted(set(imgs) - has)
    rng = random.Random(11)
    rng.shuffle(neg_ids)
    sel = neg_ids[:N_NEG]
    idir = DS / "images/train"
    ldir = DS / "labels/train"
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(COCO / "train2017.zip")
    names = set(zf.namelist())
    n = 0
    for iid in sel:
        fn = imgs[iid]["file_name"]
        member = f"train2017/{fn}"
        if member not in names:
            continue
        with zf.open(member) as src:
            im = Image.open(src).convert("RGB")
            if im.size != (320, 240):
                im = im.resize((320, 240), Image.BILINEAR)
            stem = f"neg_{Path(fn).stem}"
            im.save(idir / (stem + ".jpg"), quality=95)
        (ldir / (stem + ".txt")).write_text("")
        n += 1
        if n % 500 == 0:
            print("neg", n, flush=True)
    print("negatives written", n)

    # duplicate rare web positives
    web_train = [p for p in sorted((DS / "images/train").glob("web_*.jpg"))]
    for p in web_train:
        lp = DS / "labels/train" / (p.stem + ".txt")
        for k in range(1, DUP):
            q = idir / f"{p.stem}_r{k}.jpg"
            shutil.copy2(p, q)
            shutil.copy2(lp, ldir / f"{p.stem}_r{k}.txt")
    print("duplicated web", len(web_train), "x", DUP)

    # user's failure photos as negatives
    for src, stem in ((ROOT / "work/q_relu6/real_case.png", "hardneg_user1"),
                      (ROOT / "work/q_relu6/real_case2.png", "hardneg_user2")):
        im = Image.open(src).convert("RGB").resize((320, 240), Image.BILINEAR)
        im.save(idir / (stem + ".jpg"), quality=95)
        (ldir / (stem + ".txt")).write_text("")

    # training list: 6000 in-domain + 5000 COCO targets + web/neg/dups
    dl = sorted((ROOT / "01_dataset/ds_local/images/train").glob("*.png"))
    stems = {p.stem for p in dl}
    extra = [p for p in sorted((ROOT / "01_dataset/ds_all/images/train").glob("*.png")) if p.stem not in stems]
    coco_pool = sorted((ROOT / "work/coco_train/images/train").glob("*.jpg"))
    targets = [p for p in coco_pool if (ROOT / "work/coco_train/labels/train" / (p.stem + ".txt")).read_text().strip()]
    rng.shuffle(targets)
    coco_sel = targets[:5000]
    ds_web = [p for p in sorted(idir.glob("*.jpg"))]
    allp = dl + extra + coco_sel + ds_web
    out = ROOT / "work/ds_mixed/train_web.txt"
    out.write_text("\n".join(str(p).replace("\\", "/") for p in allp) + "\n", encoding="utf-8")
    coco_n = len(coco_sel) + sum(1 for p in ds_web if p.stem.startswith("neg_"))
    print(f"total={len(allp)} domain={len(dl)+len(extra)} coco_targets={len(coco_sel)} webneg={len(ds_web)-len(web_train)*DUP}")


if __name__ == "__main__":
    main()
