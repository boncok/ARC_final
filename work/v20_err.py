# -*- coding: utf-8 -*-
"""Error analysis: student vs teacher on the honest 320-image holdout (vc).

Read-only w.r.t. existing data; prints diagnostics only.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
OUT = ROOT / "FINAL_VONG_LOAI"
sys.path.insert(0, str(SOL / "lib"))
sys.path.insert(0, str(OUT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec)
sys.modules["evalq"] = m
spec.loader.exec_module(m)
import detlib

IMG = ROOT / "qual_ds/images/val"
LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt.items() if k in keep}

WEIGHTS = sys.argv[1:] or [str(OUT / "work/runs/q_liteM/weights/last.pt"),
                          str(OUT / "models/teacher_q_m320_best.pt")]


def buckets(area):
    if area < 64:
        return "<64"
    if area < 256:
        return "64-256"
    if area < 1024:
        return "256-1k"
    return ">1k"


for w in WEIGHTS:
    p = detlib.predict_dir(w, IMG, imgsz=[240, 320], conf=0.0001, iou=0.65, tta=False, max_det=100)
    p = {k: v for k, v in p.items() if k in gt}
    _, aps = m.ap_at_iou(p, gt, 0.5)
    print("=" * 100)
    print(Path(w).parent.parent.name + "/" + Path(w).name)
    print("  per-class AP50:", {c: (round(v, 4) if v is not None else None) for c, v in sorted(aps.items())})

    # matched recall / precision over ALL preds (conf 0.0001) and at conf>=0.5
    for thr in (0.0001, 0.5):
        npos = sum(len(g["cls"]) for g in gt.values())
        tp = fp = 0
        miss_by_bucket = {}
        tot_by_bucket = {}
        conf_fp = {}
        for name, g in gt.items():
            gb, gc = g["boxes"], g["cls"]
            area = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
            for a in area:
                b = buckets(a)
                tot_by_bucket[b] = tot_by_bucket.get(b, 0) + 1
            d = p.get(name)
            matched = np.zeros(len(gb), bool)
            if d is not None and len(d["scores"]):
                order = np.argsort(-d["scores"])
                for i in order:
                    if d["scores"][i] < thr:
                        continue
                    ov = detlib.iou_matrix(d["boxes"][i:i + 1], gb)[0]
                    j = int(np.argmax(ov))
                    ok = ov[j] >= 0.5 and d["cls"][i] == gc[j] and not matched[j]
                    if ok:
                        matched[j] = True
                        tp += 1
                    else:
                        fp += 1
                        if d["scores"][i] >= 0.5:
                            key = (int(d["cls"][i]), int(gc[j]) if ov[j] >= 0.5 else -1)
                            conf_fp[key] = conf_fp.get(key, 0) + 1
            for j in range(len(gb)):
                if not matched[j]:
                    b = buckets(area[j])
                    miss_by_bucket[b] = miss_by_bucket.get(b, 0) + 1
        print(f"  conf>={thr}: recall={tp / npos:.4f} precision={tp / max(tp + fp, 1):.4f} tp={tp} fp={fp} npos={npos}")
        if thr == 0.0001:
            print("  missed GT by area:", {b: f"{miss_by_bucket.get(b, 0)}/{tot_by_bucket.get(b, 0)}"
                                          for b in ("<64", "64-256", "256-1k", ">1k")})
        else:
            top = sorted(conf_fp.items(), key=lambda kv: -kv[1])[:8]
            print("  high-conf FP (pred_cls,gt_cls;-1=no overlap):", top)