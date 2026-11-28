# -*- coding: utf-8 -*-
"""Eval on held-out mon split (92 imgs, never used for training)."""
import argparse, importlib.util, sys, time
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
OUT = ROOT / "FINAL_VONG_LOAI"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib")); sys.path.insert(0, str(OUT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--conf", type=float, default=0.0001)
ap.add_argument("--iou", type=float, default=0.65)
ap.add_argument("--imgsz", type=str, default="240x320")
a = ap.parse_args()
H, W = [int(x) for x in a.imgsz.split("x")]
IMG = OUT / "work/ds_all/images/mon"; LAB = OUT / "work/ds_all/labels/mon"
gt = m.load_gt(IMG, LAB)
print(f"{'model':34s} {'mAP50':>7} {'mAP50-95':>8} {'boxes':>7} {'sec':>4}", flush=True)
for w in a.weights:
    t0 = time.time()
    p = detlib.predict_dir(w, IMG, imgsz=[H, W], conf=a.conf, iou=a.iou, tta=False, max_det=100)
    p = {k: v for k, v in p.items() if k in gt}
    ap50, ap5095, _ = m.evaluate(p, gt)
    nbox = sum(len(v["boxes"]) for v in p.values())
    print(f"{Path(w).parent.parent.name+'/'+Path(w).name:34s} {ap50:7.4f} {ap5095:8.4f} {nbox:7d} {time.time()-t0:4.0f}", flush=True)
