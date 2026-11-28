# -*- coding: utf-8 -*-
"""Combined train list: ds_local + ds_all extras + COCO val2017 train + COCO train2017 sample."""
from pathlib import Path

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
OUT = ROOT / "work/ds_mixed/train_all.txt"

dl = sorted((ROOT / "work/ds_local/images/train").glob("*.png"))
local_stems = {p.stem for p in dl}
extra = [p for p in sorted((ROOT / "work/ds_all/images/train").glob("*.png")) if p.stem not in local_stems]
coco_val = sorted((ROOT / "work/coco/images/train_sq").glob("*.jpg"))
coco_train_list = ROOT / "work/coco_train/list.txt"
coco_train = [Path(l.strip()) for l in coco_train_list.read_text(encoding="utf-8").splitlines() if l.strip()] if coco_train_list.exists() else []

allp = dl + extra + coco_val + coco_train
OUT.write_text("\n".join(str(p).replace("\\", "/") for p in allp) + "\n", encoding="utf-8")
print(f"ds_local={len(dl)} ds_all_extra={len(extra)} coco_val={len(coco_val)} coco_train={len(coco_train)} total={len(allp)}")
print(f"coco share={(len(coco_val)+len(coco_train))/len(allp):.3f}")
