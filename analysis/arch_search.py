# -*- coding: utf-8 -*-
"""Đếm tham số cho các kiến trúc ứng viên ≤ 200.000 (có/không có mức P2).

P2 (stride 4) giúp vật thể nhỏ: 40,4% box trong bộ vòng loại < 32×32 px.
Mục tiêu: tìm scale vừa chạm trần 200k với 4 mức Detect.
"""
import sys
from pathlib import Path

import torch
from ultralytics.nn.tasks import DetectionModel

OUT = Path(r"F:\tele\edge-ai-challenge-2026-lan-2\qual_work\tiny")

BASE_BACKBONE = """
- [-1, 1, Conv, [64, 3, 2]]
- [-1, 1, Conv, [128, 3, 2]]
- [-1, 2, C3k2, [256, False, 0.25]]
- [-1, 1, Conv, [256, 3, 2]]
- [-1, 2, C3k2, [512, False, 0.25]]
- [-1, 1, Conv, [512, 3, 2]]
- [-1, 2, C3k2, [512, True]]
- [-1, 1, Conv, [1024, 3, 2]]
- [-1, 2, C3k2, [1024, True]]
- [-1, 1, SPPF, [1024, 5]]
- [-1, 2, C2PSA, [1024]]
"""

HEAD_P3P5 = """
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 6], 1, Concat, [1]]
- [-1, 2, C3k2, [512, False]]
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 4], 1, Concat, [1]]
- [-1, 2, C3k2, [256, False]]
- [-1, 1, Conv, [256, 3, 2]]
- [[-1, 13], 1, Concat, [1]]
- [-1, 2, C3k2, [512, False]]
- [-1, 1, Conv, [512, 3, 2]]
- [[-1, 10], 1, Concat, [1]]
- [-1, 2, C3k2, [1024, True]]
- [[16, 19, 22], 1, Detect, [nc]]
"""

HEAD_P2P5 = """
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 6], 1, Concat, [1]]
- [-1, 2, C3k2, [512, False]]
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 4], 1, Concat, [1]]
- [-1, 2, C3k2, [256, False]]
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 1], 1, Concat, [1]]
- [-1, 2, C3k2, [128, False]]
- [-1, 1, Conv, [256, 3, 2]]
- [[-1, 16], 1, Concat, [1]]
- [-1, 2, C3k2, [256, False]]
- [-1, 1, Conv, [512, 3, 2]]
- [[-1, 13], 1, Concat, [1]]
- [-1, 2, C3k2, [512, False]]
- [-1, 1, Conv, [1024, 3, 2]]
- [[-1, 10], 1, Concat, [1]]
- [-1, 2, C3k2, [1024, True]]
- [[19, 22, 25, 28], 1, Detect, [nc]]
"""


def build(depth, width, maxch, p2):
    head = HEAD_P2P5 if p2 else HEAD_P3P5
    txt = f"nc: 7\nscales:\n  t: [{depth}, {width}, {maxch}]\nbackbone:{BASE_BACKBONE}\nhead:{head}"
    p = OUT / ("_tmp_p2.yaml" if p2 else "_tmp_p3.yaml")
    p.write_text(txt)
    m = DetectionModel(str(p), nc=7, verbose=False)
    return sum(x.numel() for x in m.parameters()), p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'arch':22s} {'depth':>6s} {'width':>6s} {'maxch':>6s} {'params':>9s} {'fit':>4s}")
    # hiện tại
    n, _ = build(2.0, 0.13, 96, False)
    print(f"{'P3-P5 (hiện tại)':22s} {2.0:6.2f} {0.13:6.2f} {96:6d} {n:9,d} {'OK' if n<=200000 else 'NO':>4s}")

    # dò P2: giảm depth/width để nhường chỗ cho mức thứ 4
    for depth in (1.0, 1.25, 1.5, 1.75):
        for width in (0.10, 0.11, 0.13):
            for maxch in (64, 96):
                n, _ = build(depth, width, maxch, True)
                if n <= 200000:
                    print(f"{'P2-P5':22s} {depth:6.2f} {width:6.2f} {maxch:6d} {n:9,d} {'OK':>4s}")
    print("\n-- P3-P5 quanh 200k --")
    for depth in (1.75, 2.0, 2.25, 2.5):
        for width in (0.11, 0.13, 0.14):
            n, _ = build(depth, width, 96, False)
            if n <= 200000:
                print(f"{'P3-P5':22s} {depth:6.2f} {width:6.2f} {96:6d} {n:9,d} {'OK':>4s}")


if __name__ == "__main__":
    main()
