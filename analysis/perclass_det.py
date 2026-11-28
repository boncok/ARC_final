# -*- coding: utf-8 -*-
"""Kiem tra 'giu top-K box THEO TUNG LOP' thay vi top-K toan cuc.

Ly do: AP50 tinh rieng tung lop => cat bot box cua lop khac khong lam mat AP cua lop nay.
Kiem dinh tren 2 nua val doc lap (A/B) de tranh overfit.
"""
import importlib.util, sys
import numpy as np
from pathlib import Path
ROOT = Path("F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(ROOT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

CACHE = ROOT / "qual_work/predcache_soupc.npz"
z = np.load(CACHE, allow_pickle=True)
names = list(z["names"])
IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt.items() if k in keep}
files = sorted(gt)
A, B = files[0::2], files[1::2]


def build(per_cls, iou=0.65, conf=0.0005, shrink=1.0):
    pred = {}
    for n in names:
        b, s, c = z[f"{n}|b"], z[f"{n}|s"], z[f"{n}|c"]
        out = []
        for k in range(7):
            sel = (c == k) & (s >= conf)
            if not sel.any():
                continue
            r = detlib.nms(b[sel], s[sel], np.full(int(sel.sum()), k), iou)
            bb, ss = r["boxes"], r["scores"]
            if per_cls and len(ss) > per_cls:
                o = np.argsort(-ss)[:per_cls]
                bb, ss = bb[o], ss[o]
            out.append((bb, ss, np.full(len(ss), k)))
        if not out:
            pred[n] = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}
            continue
        bb = np.concatenate([o[0] for o in out]); ss = np.concatenate([o[1] for o in out])
        cc = np.concatenate([o[2] for o in out])
        cx = (bb[:, 0] + bb[:, 2]) / 2; cy = (bb[:, 1] + bb[:, 3]) / 2
        w = (bb[:, 2] - bb[:, 0]) * shrink; h = (bb[:, 3] - bb[:, 1]) * shrink
        bb = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        bb[:, [0, 2]] = bb[:, [0, 2]].clip(0, 320); bb[:, [1, 3]] = bb[:, [1, 3]].clip(0, 240)
        pred[n] = {"boxes": bb, "scores": ss, "cls": cc}
    return pred


print(f"{'cfg':28s} {'A':>7} {'B':>7} {'all':>7}")
for per_cls, shrink in [(0, 1.0), (0, 0.96), (100, 1.0), (200, 1.0), (100, 0.96), (0, 0.94)]:
    p = build(per_cls, shrink=shrink)
    a = m.evaluate({k: p[k] for k in A}, {k: gt[k] for k in A})[0]
    b = m.evaluate({k: p[k] for k in B}, {k: gt[k] for k in B})[0]
    al = m.evaluate(p, gt)[0]
    print(f"per_cls={per_cls:<5} shrink={shrink:<5}   {a:7.4f} {b:7.4f} {al:7.4f}")
