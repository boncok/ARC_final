# -*- coding: utf-8 -*-
import sys, time
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
import torch
from ultralytics import YOLO
m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt").model.to("xpu:0")
for p in m.parameters():
    p.requires_grad_(True)
    p.grad = torch.randn_like(p)
params = [p for p in m.parameters() if p.grad is not None]
print("n_params_tensors", len(params), flush=True)
def bench(tag, fn):
    for _ in range(2): fn()
    torch.xpu.synchronize(); t0 = time.perf_counter()
    for _ in range(5): fn()
    torch.xpu.synchronize()
    print(f"{tag}: {(time.perf_counter()-t0)/5*1000:.0f} ms", flush=True)
bench("default", lambda: torch.nn.utils.clip_grad_norm_(params, 10.0))
bench("foreach=True", lambda: torch.nn.utils.clip_grad_norm_(params, 10.0, foreach=True))
bench("foreach=False", lambda: torch.nn.utils.clip_grad_norm_(params, 10.0, foreach=False))
opt = torch.optim.AdamW(params, lr=0.001)
bench("opt.step", lambda: opt.step())
