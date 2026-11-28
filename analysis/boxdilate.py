# -*- coding: utf-8 -*-
"""Quet he so noi/thu box tren cache prediction (mien phi, khong train lai).

Cache giu raw detections (conf .0005, iou .9) => phai NMS lai truoc khi do.
"""
import argparse, importlib.util, sys
import numpy as np
from pathlib import Path

ROOT = Path("F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(ROOT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--conf", type=float, default=0.0005)
ap.add_argument("--iou", type=float, default=0.65)
ap.add_argument("--max_det", type=int, default=100)
a = ap.parse_args()

z = np.load(a.cache, allow_pickle=True)
names = list(z["names"])
IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt.items() if k in keep}


def build(sx, sy):
    pred = {}
    for n in names:
        b = z[f"{n}|b"]; s = z[f"{n}|s"]; c = z[f"{n}|c"]
        if len(b) == 0:
            pred[n] = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}
            continue
        out = detlib.nms(b, s, c, a.iou)
        bb, ss, cc = out["boxes"], out["scores"], out["cls"]
        if a.max_det and len(bb) > a.max_det:
            o = np.argsort(-ss)[:a.max_det]
            bb, ss, cc = bb[o], ss[o], cc[o]
        cx = (bb[:, 0] + bb[:, 2]) / 2; cy = (bb[:, 1] + bb[:, 3]) / 2
        w = (bb[:, 2] - bb[:, 0]) * sx; h = (bb[:, 3] - bb[:, 1]) * sy
        bb = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        bb[:, [0, 2]] = bb[:, [0, 2]].clip(0, 320)
        bb[:, [1, 3]] = bb[:, [1, 3]].clip(0, 240)
        pred[n] = {"boxes": bb, "scores": ss, "cls": cc}
    return pred


print(f"{'sx':>5} {'sy':>5} {'mAP50':>7} {'mAP50-95':>9}")
best = (0, 0, 0)
for sx, sy in [(1.0, 1.0), (0.98, 0.98), (0.96, 0.96), (0.94, 0.94),
               (1.02, 1.02), (1.04, 1.04), (1.06, 1.06),
               (0.96, 1.0), (1.0, 0.96), (0.98, 1.02), (1.02, 0.98),
               (0.95, 1.0), (1.0, 0.95), (1.02, 1.0), (1.0, 1.02)]:
    ap50, ap95, _ = m.evaluate(build(sx, sy), gt)
    mark = ""
    if ap50 > best[0]:
        best = (ap50, sx, sy); mark = "  <--"
    print(f"{sx:5.2f} {sy:5.2f} {ap50:7.4f} {ap95:9.4f}{mark}")
print(f"BEST sx={best[1]} sy={best[2]} mAP50={best[0]:.4f}")
