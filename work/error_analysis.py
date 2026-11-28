# -*- coding: utf-8 -*-
"""Error analysis of a detector on the clean 320-image val split."""
import importlib.util, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
em = importlib.util.module_from_spec(spec); sys.modules["evalq"] = em; spec.loader.exec_module(em)
import detlib

weights = sys.argv[1]
IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt_all = em.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt_all.items() if k in keep}
pred = detlib.predict_dir(weights, IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
pred = {k: v for k, v in pred.items() if k in gt}

names = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
print("overall", em.evaluate(pred, gt)[:2])
for c in range(7):
    g = {k: {"boxes": v["boxes"][v["cls"] == c], "cls": np.zeros((v["cls"] == c).sum(), int)} for k, v in gt.items()}
    g = {k: v for k, v in g.items() if len(v["boxes"])}
    p = {k: {"boxes": v["boxes"][v["cls"] == c], "scores": v["scores"][v["cls"] == c], "cls": np.zeros((v["cls"] == c).sum(), int)} for k, v in pred.items()}
    if not g:
        continue
    ap50, ap5095, _ = em.evaluate(p, g)
    ngt = sum(len(v["boxes"]) for v in g.values())
    print(f"  {names[c]:8s} AP50 {ap50:.4f} AP50-95 {ap5095:.4f} ngt {ngt}")

# recall by object size bucket (IoU>=0.5, any pred class match)
def area(b):
    return max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))

buckets = [(0, 64), (64, 256), (256, 1024), (1024, 4096), (4096, 1e9)]
stats = {b: [0, 0] for b in buckets}
ious = []
for k in gt:
    g = gt[k]["boxes"]; gc = gt[k]["cls"]
    p = pred[k]["boxes"]; pc = pred[k]["cls"]
    parea = np.array([area(b) for b in p]) if len(p) else np.zeros(0)
    for bb, cc in zip(g, gc):
        a = area(bb)
        b = next(b for b in buckets if b[0] <= a < b[1])
        stats[b][1] += 1
        best = 0.0
        if len(p):
            x1 = np.maximum(bb[0], p[:, 0]); y1 = np.maximum(bb[1], p[:, 1])
            x2 = np.minimum(bb[2], p[:, 2]); y2 = np.minimum(bb[3], p[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            ua = a + parea - inter
            iou = inter / np.maximum(ua, 1e-9)
            m = pc == cc
            iou = np.where(m, iou, 0)
            best = float(iou.max()) if len(iou) else 0.0
            ious.append(best)
        if best >= 0.5:
            stats[b][0] += 1
for b in buckets:
    hit, tot = stats[b]
    print(f"  area {b[0]:5.0f}-{b[1] if b[1]<1e9 else 'inf':>6} ngt {tot:6d} recall50 {hit/max(tot,1):.4f}")
arr = np.array(ious)
print("median best IoU", float(np.median(arr)), "frac<0.3", float((arr < 0.3).mean()), "frac0.3-0.5", float(((arr >= 0.3) & (arr < 0.5)).mean()))
