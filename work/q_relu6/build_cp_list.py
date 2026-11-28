# -*- coding: utf-8 -*-
"""Mixed list for copy-paste fine-tune: in-domain + synthetic + COCO/web."""
import random
import sys
from pathlib import Path

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
RES = sys.argv[1] if len(sys.argv) > 1 else "320x240"


def main():
    dl = sorted((ROOT / "work/ds_local/images/train").glob("*.png"))
    stems = {p.stem for p in dl}
    extra = [p for p in sorted((ROOT / "work/ds_all/images/train").glob("*.png")) if p.stem not in stems]
    syn = sorted((ROOT / f"work/synth/{RES}/images/train").glob("*.jpg"))
    coco_pool = sorted((ROOT / "work/coco_train/images/train").glob("*.jpg"))
    targets = [p for p in coco_pool if (ROOT / "work/coco_train/labels/train" / (p.stem + ".txt")).read_text().strip()]
    rng = random.Random(21)
    rng.shuffle(targets)
    coco = targets[:2500]
    web_neg = sorted((ROOT / "work/webdata/ds/images/train").glob("neg_*.jpg"))[:1500]
    web = [p for p in sorted((ROOT / "work/webdata/ds/images/train").glob("*.jpg")) if not p.stem.startswith("neg_")]
    allp = dl + extra + syn + coco + web_neg + web
    out = ROOT / ("work/ds_mixed/train_cp.txt" if RES == "320x240" else f"work/ds_mixed/train_cp_{RES}.txt")
    out.write_text("\n".join(str(p).replace("\\", "/") for p in allp) + "\n", encoding="utf-8")
    print(f"domain={len(dl)+len(extra)} syn={len(syn)} coco_targets={len(coco)} neg={len(web_neg)} web={len(web)} total={len(allp)}")


if __name__ == "__main__":
    main()
