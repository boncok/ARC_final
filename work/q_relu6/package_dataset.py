# -*- coding: utf-8 -*-
"""Copy exactly the files referenced by train_da2.txt into FINAL_SUBMISSION/01_dataset."""
import shutil, sys
from pathlib import Path

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
DST = ROOT / "FINAL_SUBMISSION/01_dataset"
GROUPS = [
    ("work/ds_local/images/train/", "ds_local"),
    ("work/ds_all/images/train/", "ds_all"),
    ("work/synth2/320x240/images/train/", "synth2"),
    ("work/synth3/320x240/images/train/", "synth3"),
    ("work/coco_train/images/train/", "coco"),
    ("work/webdata/ds/images/train/", "web"),
]

def group_of(rel):
    for pre, g in GROUPS:
        if rel.startswith(pre):
            return g, rel[len(pre):]
    raise SystemExit("unknown source: " + rel)

lines = [l.strip() for l in (ROOT / "work/ds_mixed/train_da2.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
seen, out = set(), []
copied_img = copied_lbl = 0
for ln in lines:
    rel = ln.replace(chr(92), "/").replace(str(ROOT).replace(chr(92), "/") + "/", "")
    g, name = group_of(rel)
    key = (g, name)
    out.append(f"{g}/images/{name}")
    if key in seen:
        continue
    seen.add(key)
    src_img = ROOT / rel
    stem = Path(name).stem
    src_lbl = src_img.parent.parent.parent / "labels" / "train" / (stem + ".txt")
    d_img = DST / g / "images" / name
    d_lbl = DST / g / "labels" / (stem + ".txt")
    d_img.parent.mkdir(parents=True, exist_ok=True)
    d_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_img, d_img); copied_img += 1
    if src_lbl.exists():
        shutil.copy2(src_lbl, d_lbl); copied_lbl += 1
    else:
        d_lbl.write_text("", encoding="utf-8")

# validation split (in-domain)
for sub in ("vc",):
    si = ROOT / "work/ds_local/images" / sub
    for p in sorted(si.glob("*")):
        di = DST / "val_vc/images" / p.name
        di.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, di)
        sl = ROOT / "work/ds_local/labels" / sub / (p.stem + ".txt")
        dl = DST / "val_vc/labels" / (p.stem + ".txt")
        dl.parent.mkdir(parents=True, exist_ok=True)
        if sl.exists():
            shutil.copy2(sl, dl)
        else:
            dl.write_text("", encoding="utf-8")

(DST / "train_da2.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
yaml = """# Dataset manifest for domain-adaptation training.
# Replace __DATASET_ROOT__ with the absolute path of this 01_dataset folder
# (training/run_detect_transfer.sh does this automatically).
path: __DATASET_ROOT__
train: train_da2.txt
val: val_vc/images
names:
  0: bottle
  1: cup
  2: phone
  3: book
  4: mouse
  5: box
  6: toy_car
"""
(DST / "data_da2.yaml").write_text(yaml, encoding="utf-8")
print("unique images", len(seen), "copied", copied_img, "labels", copied_lbl, "lines", len(out))
