# -*- coding: utf-8 -*-
"""Sinh yaml YOLO11 P2-P4 (Detect tai P2/4, P3/8, P4/16 -> max stride 16).

Loi ich: 240 chia het cho 16 => model nhan dung 240x320, khong can letterbox,
khong dem 80px nhu stride-32, va co luoi stride-4 cho vat the nho.
"""
import sys
from pathlib import Path

HDR = """# YOLO11 P2-P4 (Detect P2/4, P3/8, P4/16)
nc: 80
scales:
  n: [{d}, {w}, {mc}]
  s: [{d}, {w}, {mc}]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]        # 0  P1/2
  - [-1, 1, Conv, [128, 3, 2]]       # 1  P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]  # 2  (giong het yolo11 -> transfer duoc)
  - [-1, 1, Conv, [256, 3, 2]]       # 3  P3/8
  - [-1, 2, C3k2, [256, False, 0.25]]  # 4
  - [-1, 1, Conv, [512, 3, 2]]       # 5  P4/16
  - [-1, 2, C3k2, [512, True]]       # 6
  - [-1, 1, Conv, [1024, 3, 2]]      # 7  P5/32
  - [-1, 2, C3k2, [1024, True]]      # 8
  - [-1, 1, SPPF, [1024, 5]]         # 9
  - [-1, 2, C2PSA, [1024]]           # 10
head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 11
  - [[-1, 6], 1, Concat, [1]]        # 12  P4
  - [-1, 2, C3k2, [512, False]]      # 13
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 14
  - [[-1, 4], 1, Concat, [1]]        # 15  P3
  - [-1, 2, C3k2, [256, False]]      # 16  P3/8
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 17
  - [[-1, 2], 1, Concat, [1]]        # 18  P2
  - [-1, 2, C3k2, [{hp}, False]]     # 19  P2/4   <- detect
  - [-1, 1, Conv, [128, 3, 2]]       # 20
  - [[-1, 16], 1, Concat, [1]]       # 21  P3
  - [-1, 2, C3k2, [256, False]]      # 22  P3/8   <- detect
  - [-1, 1, Conv, [256, 3, 2]]       # 23
  - [[-1, 13], 1, Concat, [1]]       # 24  P4
  - [-1, 2, C3k2, [512, False]]      # 25  P4/16  <- detect
  - [[19, 22, 25], 1, Detect, [nc]]  # 26  Detect(P2, P3, P4) max stride 16
"""


def build(d, w, mc, out, hp=128):
    Path(out).write_text(HDR.format(d=d, w=w, mc=mc, hp=hp))


def count(path, nc=7):
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel(path, nc=nc, verbose=False)
    return sum(p.numel() for p in m.parameters()), m


if __name__ == "__main__":
    tmp = Path("qual_work/p2/_cand.yaml")
    rows = []
    for d in (1.25, 1.5, 1.75, 2.0):
        for w in (0.09, 0.10, 0.11, 0.125, 0.13, 0.14, 0.15):
            build(d, w, 64, tmp)
            try:
                n, _ = count(tmp)
            except Exception as e:
                print("ERR", d, w, e); continue
            rows.append((n, d, w))
    ok = [r for r in rows if r[0] <= 200_000]
    for n, d, w in sorted(ok, reverse=True)[:8]:
        print(f"OK  d={d:<5} w={w:<6} params={n:,}")
