# -*- coding: utf-8 -*-
import sys, time
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
import torch
from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
m = YOLO(str(ROOT/"qual_work/q_p2a_best.pt")).model.to("xpu:0")
m.train()
print("params", sum(p.numel() for p in m.parameters()), "stride", m.stride, flush=True)
for bs in (16, 32, 64):
    x = torch.randn(bs,3,320,320, device="xpu:0")
    def step():
        y = m(x)
        if isinstance(y, dict):
            ts = [v for v in y.values() if torch.is_tensor(v)]
        elif isinstance(y, (list,tuple)):
            ts = [t for t in y if torch.is_tensor(t)]
        else:
            ts = [y]
        loss = sum(t.float().mean() for t in ts)
        loss.backward(); m.zero_grad()
    for _ in range(3): step()
    torch.xpu.synchronize()
    t0=time.time()
    for _ in range(10): step()
    torch.xpu.synchronize()
    dt=(time.time()-t0)/10
    print(f"bs={bs}: {dt*1000:.0f} ms/it  ({bs/dt:.0f} img/s)", flush=True)
    del x
