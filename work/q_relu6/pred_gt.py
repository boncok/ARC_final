# -*- coding: utf-8 -*-
"""Per-image pred vs GT counts for a npz on the web val set."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(ROOT / "export/relu6"))
from eval_real import THR, NAMES
npz = ROOT / "work/q_relu6" / (sys.argv[1] + ".npz")
d = np.load(npz, allow_pickle=True)
lab = ROOT / "work/webdata/ds/labels/val"
for f in sorted(lab.glob("*.txt")):
    c = d.get(f.stem + "_c"); s = d.get(f.stem + "_s")
    gt = np.zeros(7, int)
    for l in f.read_text().splitlines():
        if l.strip():
            gt[int(l.split()[0])] += 1
    pc = np.zeros(7, int)
    if c is not None and len(c):
        for k in range(7):
            pc[k] = int(((c == k) & (s >= THR[k])).sum())
    diff = " ".join(f"{NAMES[k]}={pc[k]}/{gt[k]}" for k in range(7) if pc[k] or gt[k])
    print(f"{f.stem[-22:]:24s} {diff}")
