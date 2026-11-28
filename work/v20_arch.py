# -*- coding: utf-8 -*-
"""Param-budget sweep for the v20 architecture family (liteC).

Builds candidate YAMLs (same topology as liteB, channels/head width variable),
swaps in DetectLite, prints exact param counts. CPU only, writes nothing.
"""
import sys
from pathlib import Path

OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(OUT / "work"))
import lite_head  # noqa: F401
from ultralytics.nn.tasks import DetectionModel


def yaml_of(b2, b3, b4, b5, c2psa=True):
    bb = [
        [-1, 1, "Conv", [b2, 3, 2]],
        [-1, 1, "Conv", [b2, 3, 2]],
        [-1, 2, "C3k2", [b2, False, 0.25]],
        [-1, 1, "Conv", [b3, 3, 2]],
        [-1, 2, "C3k2", [b3, False, 0.25]],
        [-1, 1, "Conv", [b4, 3, 2]],
        [-1, 2, "C3k2", [b4, False, 0.25]],
        [-1, 1, "Conv", [b5, 3, 2]],
        [-1, 2, "C3k2", [b5, True]],
        [-1, 1, "SPPF", [b5, 5]],
    ]
    if c2psa:
        bb.append([-1, 2, "C2PSA", [b5]])
    k = len(bb)  # index of first head layer
    hd = [
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 6], 1, "Concat", [1]],
        [-1, 2, "C3k2", [b4, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 4], 1, "Concat", [1]],
        [-1, 2, "C3k2", [b3, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [b2, False]],
        [-1, 1, "Conv", [b2, 3, 2]],
        [[-1, k + 5], 1, "Concat", [1]],
        [-1, 2, "C3k2", [b3, False]],
        [-1, 1, "Conv", [b3, 3, 2]],
        [[-1, k + 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [b4, False]],
        [[k + 8, k + 11, k + 14], 1, "Detect", [7]],
    ]
    return {"nc": 7, "depth_multiple": 1.0, "width_multiple": 1.0,
            "scales": {"n": [1.0, 1.0, 256]}, "backbone": bb, "head": hd}


VARIANTS = [
    ("liteB(ref)", 24, 32, 40, 56, 24, 40, True),
    ("A", 24, 32, 40, 32, 32, 64, True),
    ("B", 24, 32, 40, 32, 40, 80, True),
    ("C", 32, 40, 48, 32, 32, 64, True),
    ("D", 24, 32, 40, 40, 40, 80, True),
    ("E", 24, 32, 40, 32, 40, 80, False),
    ("F", 32, 40, 48, 40, 32, 64, False),
    ("G", 24, 32, 40, 32, 48, 96, True),
    ("H", 32, 32, 40, 32, 40, 80, True),
    ("I", 24, 32, 40, 24, 48, 96, True),
    ("J", 24, 32, 40, 32, 56, 112, True),
]

for name, b2, b3, b4, b5, box, cls, psa in VARIANTS:
    d = yaml_of(b2, b3, b4, b5, psa)
    m = DetectionModel(d, nc=7, verbose=False)
    head = m.model[-1]
    chs = [x[0].conv.in_channels for x in head.cv2]
    base = sum(p.numel() for p in m.parameters())
    hp = sum(p.numel() for p in head.parameters())
    lite = lite_head.DetectLite(nc=7, reg_max=16, ch=chs, box_ch=box, cls_ch=cls, box_dw=True)
    tot = base - hp + sum(p.numel() for p in lite.parameters())
    body = base - hp
    print(f"{name:10s} ch=({b2},{b3},{b4},{b5}) psa={int(psa)} box={box} cls={cls} "
          f"det_ch={chs} body={body:7d} head={sum(p.numel() for p in lite.parameters()):6d} "
          f"TOTAL={tot:7d} {'OK' if tot <= 200000 else 'OVER'}")