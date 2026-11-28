# -*- coding: utf-8 -*-
"""Evaluate many checkpoints/soups on clean val (320) + A/B halves.
Usage: python work/eval_many.py --weights a.pt b.pt ... [--conf 0.0005 --iou 0.65]
"""
import argparse, importlib.util, sys, time
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib")); sys.path.insert(0, str(ROOT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--conf", type=float, default=0.0005)
ap.add_argument("--iou", type=float, default=0.65)
ap.add_argument("--imgsz", type=str, default="240x320")
ap.add_argument("--halves", type=int, default=1)
a = ap.parse_args()
H, W = [int(x) for x in a.imgsz.split("x")]

IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt.items() if k in keep}
files = sorted(gt)
A, B = files[0::2], files[1::2]
gA = {k: gt[k] for k in A}; gB = {k: gt[k] for k in B}

print(f"{'model':40s} {'mAP50':>7} {'mAP50-95':>8} {'A':>7} {'B':>7} {'boxes':>8} {'sec':>5}", flush=True)
for w in a.weights:
    t0 = time.time()
    p = detlib.predict_dir(w, IMG, imgsz=[H, W], conf=a.conf, iou=a.iou, tta=False, max_det=100)
    p = {k: v for k, v in p.items() if k in gt}
    ap50, ap5095, _ = m.evaluate(p, gt)
    nbox = sum(len(v["boxes"]) for v in p.values())
    if a.halves:
        apA = m.evaluate({k: p[k] for k in A}, gA)[0]
        apB = m.evaluate({k: p[k] for k in B}, gB)[0]
    else:
        apA = apB = float("nan")
    print(f"{Path(w).name:40s} {ap50:7.4f} {ap5095:8.4f} {apA:7.4f} {apB:7.4f} {nbox:8d} {time.time()-t0:5.0f}", flush=True)
