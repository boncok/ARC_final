# -*- coding: utf-8 -*-
"""Kiem dinh hold-out: soup co that su > checkpoint don le khong, hay la nhieu val?"""
import importlib.util, sys, numpy as np
from pathlib import Path
ROOT = Path("F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(ROOT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
keep = [l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()]
gt = {k: v for k, v in gt.items() if k in keep}
files = sorted(gt)
A, B = files[0::2], files[1::2]
gA = {k: gt[k] for k in A}; gB = {k: gt[k] for k in B}

W = ["qual_work/q_kd3_final_last.pt", "qual_work/soup_kd3_c.pt", "qual_work/soup_kd3_e.pt"]
preds = {}
for w in W:
    p = detlib.predict_dir(w, IMG, imgsz=320, conf=0.0005, iou=0.65, tta=False, max_det=100)
    preds[w] = {k: v for k, v in p.items() if k in gt}

print(f"{'model':38s} {'A':>7} {'B':>7} {'all':>7}")
for w in W:
    a = m.evaluate({k: preds[w][k] for k in A}, gA)[0]
    b = m.evaluate({k: preds[w][k] for k in B}, gB)[0]
    allap = m.evaluate(preds[w], gt)[0]
    print(f"{Path(w).name:38s} {a:7.4f} {b:7.4f} {allap:7.4f}")
