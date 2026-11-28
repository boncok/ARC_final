# -*- coding: utf-8 -*-
"""Tim cau hinh P2-P4 vua <=200k params vua giu nguyen shape voi q_kd2 (de transfer toi da)."""
import sys, io, contextlib
from pathlib import Path
import torch
sys.path.insert(0, "qual_work/p2")
from make_p2 import build, count

ck = torch.load("work/runs/q_kd2/weights/best.pt", map_location="cpu", weights_only=False)
old = ck["model"] if ck.get("model") is not None else ck["ema"]
old_sd = {k: v for k, v in old.state_dict().items()}
print("q_kd2 layers:", len(old.model))

REMAP = {i: i for i in range(17)}
REMAP.update({17: 20, 18: 21, 19: 22, 20: 23, 21: 24, 22: 25})

def score(new):
    nsd = new.state_dict()
    hit = tot = 0
    for k, v in nsd.items():
        if not k.startswith("model."):
            continue
        tot += 1
        li = int(k.split(".")[1])
        if li in REMAP:
            ok = f"model.{REMAP[li]}." + ".".join(k.split(".")[2:])
            if ok in old_sd and old_sd[ok].shape == v.shape:
                hit += 1
    return hit, tot

tmp = Path("qual_work/p2/_c3.yaml")
best = []
for d in (1.5, 1.75):
    for w in (0.11, 0.115, 0.12, 0.125, 0.13):
        for mc in (64, 96):
            build(d, w, mc, tmp)
            try:
                n, m = count(tmp)
            except Exception:
                continue
            if n > 200_000:
                continue
            h, t = score(m)
            best.append((h, n, d, w, mc, t))
            print(f"d={d} w={w} mc={mc} params={n:,} matched={h}/{t}")
print()
best.sort(reverse=True)
for b in best[:5]:
    print("BEST", b)
