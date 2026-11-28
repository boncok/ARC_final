# -*- coding: utf-8 -*-
"""Test small box-scaling / score-power post-processing on the clean val split."""
import importlib.util, sys
from pathlib import Path
import numpy as np

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
em = importlib.util.module_from_spec(spec); sys.modules["evalq"] = em; spec.loader.exec_module(em)
import detlib

w = sys.argv[1]
IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt_all = em.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt_all.items() if k in keep}
pred0 = detlib.predict_dir(w, IMG, imgsz=[240, 320], conf=0.0001, iou=0.65, tta=False, max_det=100)
pred0 = {k: v for k, v in pred0.items() if k in gt}
print("base", em.evaluate(pred0, gt)[:2])

def scale(pred, s):
    out = {}
    for k, v in pred.items():
        b = v["boxes"].astype(np.float64).copy()
        if len(b):
            cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
            hw = (b[:, 2] - b[:, 0]) / 2 * s; hh = (b[:, 3] - b[:, 1]) / 2 * s
            b = np.stack([cx - hw, cy - hh, cx + hw, cy + hh], 1)
            b[:, 0::2] = b[:, 0::2].clip(0, 320); b[:, 1::2] = b[:, 1::2].clip(0, 240)
        out[k] = {"boxes": b, "scores": v["scores"], "cls": v["cls"]}
    return out

for s in (1.01, 1.02, 1.03, 1.05, 1.08):
    print(f"scale {s}", em.evaluate(scale(pred0, s), gt)[:2])
