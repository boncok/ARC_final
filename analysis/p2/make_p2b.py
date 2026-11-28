# -*- coding: utf-8 -*-
"""YOLO11 P2-P4 only (max stride 16, khong co nhanh P5) -> nhan dung 240x320.

Ly do: ban P2-P4 truoc van di qua P5/32; 240/32 = 7.5 -> P5 = 8, upsample = 16
trong khi P4 = 15 => Concat loi. Cat bo P5 thi 240 chia het cho 16 => chay duoc.
"""
from pathlib import Path

HDR = """# YOLO11 P2-P4 (max stride 16, khong P5)
nc: 80
scales:
  n: [{d}, {w}, {mc}]
  s: [{d}, {w}, {mc}]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]        # 0  P1/2
  - [-1, 1, Conv, [128, 3, 2]]       # 1  P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]  # 2
  - [-1, 1, Conv, [256, 3, 2]]       # 3  P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]  # 4
  - [-1, 1, Conv, [512, 3, 2]]       # 5  P4/16
  - [-1, 2, C3k2, [512, True]]       # 6
  - [-1, 1, SPPF, [512, 5]]          # 7
  - [-1, 2, C2PSA, [512]]            # 8  P4/16 (top)
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 9
  - [[-1, 4], 1, Concat, [1]]        # 10  P3
  - [-1, 2, C3k2, [256, False]]      # 11  P3/8
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 12
  - [[-1, 2], 1, Concat, [1]]        # 13  P2
  - [-1, {hr}, C3k2, [{hp}, False]]  # 14  P2/4   <- detect
  - [-1, 1, Conv, [128, 3, 2]]       # 15
  - [[-1, 11], 1, Concat, [1]]       # 16  P3
  - [-1, 2, C3k2, [256, False]]      # 17  P3/8   <- detect
  - [-1, 1, Conv, [256, 3, 2]]       # 18
  - [[-1, 8], 1, Concat, [1]]        # 19  P4
  - [-1, 2, C3k2, [512, False]]      # 20  P4/16  <- detect
  - [[14, 17, 20], 1, Detect, [nc]]  # 21
"""


def build(d, w, mc, out, hp=128, hr=2):
    Path(out).write_text(HDR.format(d=d, w=w, mc=mc, hp=hp, hr=hr))


def count(path, nc=7):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel(path, nc=nc, verbose=False)
    return sum(p.numel() for p in m.parameters()), m


if __name__ == "__main__":
    import torch
    tmp = Path("qual_work/p2/_p2b.yaml")
    for d in (1.5, 1.75, 2.0, 2.25, 2.5):
        for w in (0.13, 0.15, 0.17, 0.19):
            build(d, w, 96, tmp)
            n, _ = count(tmp)
            print(f"d={d} w={w}: {n:,} {'OK' if n <= 200_000 else 'OVER'}")
