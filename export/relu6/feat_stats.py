# -*- coding: utf-8 -*-
"""Measure per-module output magnitudes of the detector on real val images.

Prints, per module type, the worst |x| and the 99.9th percentile of |x| across
images. These numbers decide where and how hard to clamp for int8 PTQ.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "work"))
import lite_head  # noqa: F401
lite_head.register()
from ultralytics import YOLO
from ultralytics.nn.modules.block import C3k2, C2PSA, SPPF
from ultralytics.nn.modules.conv import Concat, Conv

CK = ROOT / "submission_v22/models/detect_q_v20e_best.pt"
N = 12
PAD = 8


def main():
    m = YOLO(str(CK)).model.eval().float()
    det = m.model
    rec = {}

    def hook(key, kind):
        def f(mod, inp, out):
            if not torch.is_tensor(out):
                return
            a = out.detach().float().abs()
            mx = float(a.max())
            q = float(torch.quantile(a.flatten()[: 1 << 20], 0.999)) if a.numel() else 0.0
            r = rec.setdefault((kind, key), {"max": 0.0, "p999": 0.0})
            r["max"] = max(r["max"], mx)
            r["p999"] = max(r["p999"], q)
        return f

    types = (C3k2, C2PSA, SPPF, Concat)
    for i, mod in enumerate(det):
        if isinstance(mod, types):
            mod.register_forward_hook(hook(i, type(mod).__name__))

    names = sorted(p.name for p in (ROOT.parent / "qual_ds/images/val").glob("*.png"))[:N]
    imgs = []
    for n in names:
        im = Image.open(ROOT.parent / "qual_ds/images/val" / n).convert("RGB").resize((320, 240), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        x = torch.from_numpy(a).permute(2, 0, 1)
        x = torch.cat([torch.full((3, PAD, 320), 114 / 255.0), x,
                       torch.full((3, PAD, 320), 114 / 255.0)], dim=1)
        imgs.append(x)
    xb = torch.stack(imgs)
    with torch.no_grad():
        for i in range(xb.shape[0]):
            m(xb[i : i + 1])

    print(f"{'layer':>5s} {'kind':8s} {'max':>10s} {'p99.9':>10s}")
    for (kind, i), r in sorted(rec.items(), key=lambda kv: -kv[1]["max"])[:20]:
        print(f"{i:5d} {kind:8s} {r['max']:10.2f} {r['p999']:10.3f}")


if __name__ == "__main__":
    main()
