# -*- coding: utf-8 -*-
"""Build the domain-adaptation list: in-domain + synth2 + web + COCO negatives."""
import os
import random
from pathlib import Path
ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
dl = sorted((ROOT / "01_dataset/ds_local/images").glob("*.png"))
stems = {p.stem for p in dl}
extra = [p for p in sorted((ROOT / "01_dataset/ds_all/images").glob("*.png")) if p.stem not in stems]
syn = sorted((ROOT / "01_dataset/synth2/images").glob("*.jpg"))
syn3 = sorted((ROOT / "01_dataset/synth3/images").glob("*.jpg"))
web_neg = sorted((ROOT / "01_dataset/web/images").glob("neg_*.jpg"))[:1500]
web = [p for p in sorted((ROOT / "01_dataset/web/images").glob("*.jpg")) if not p.stem.startswith("neg_")]
pool = sorted((ROOT / "01_dataset/coco/images").glob("*.jpg"))
targets = [p for p in pool if (ROOT / "01_dataset/coco/labels" / (p.stem + ".txt")).read_text().strip()]
rng = random.Random(31)
rng.shuffle(targets)
coco = targets[:2500]
allp = dl + extra + syn + syn3 * 2 + web + web_neg + coco
out = ROOT / "01_dataset/train_da2.txt"
DS = ROOT / "01_dataset"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(p.relative_to(DS).as_posix() for p in allp) + "\n", encoding="utf-8")
print("domain", len(dl) + len(extra), "synth2", len(syn), "synth3", len(syn3) * 2, "web", len(web), "neg", len(web_neg), "coco", len(coco), "total", len(allp))
