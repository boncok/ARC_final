# -*- coding: utf-8 -*-
"""Build the domain-adaptation list: in-domain + synth2 + web + COCO negatives."""
import random
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
dl = sorted((ROOT / "work/ds_local/images/train").glob("*.png"))
stems = {p.stem for p in dl}
extra = [p for p in sorted((ROOT / "work/ds_all/images/train").glob("*.png")) if p.stem not in stems]
syn = sorted((ROOT / "work/synth2/320x240/images/train").glob("*.jpg"))[:3000]
syn3 = sorted((ROOT / "work/synth3/320x240/images/train").glob("*.jpg"))
web_neg = sorted((ROOT / "work/webdata/ds/images/train").glob("neg_*.jpg"))[:1500]
web = [p for p in sorted((ROOT / "work/webdata/ds/images/train").glob("*.jpg")) if not p.stem.startswith("neg_")]
pool = sorted((ROOT / "work/coco_train/images/train").glob("*.jpg"))
targets = [p for p in pool if (ROOT / "work/coco_train/labels/train" / (p.stem + ".txt")).read_text().strip()]
rng = random.Random(31)
rng.shuffle(targets)
coco = targets[:2500]
allp = dl + extra + syn + syn3 * 2 + web + web_neg + coco
out = ROOT / "work/ds_mixed/train_da2.txt"
out.write_text("\n".join(str(p).replace(chr(92), "/") for p in allp) + "\n", encoding="utf-8")
print("domain", len(dl) + len(extra), "synth2", len(syn), "synth3", len(syn3) * 2, "web", len(web), "neg", len(web_neg), "coco", len(coco), "total", len(allp))