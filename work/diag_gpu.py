import sys, time
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
import torch
from ultralytics import YOLO
m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt").model.to("xpu:0")
m.train()
for p in m.parameters(): p.requires_grad_(True)
print("param_req_grad", sum(p.requires_grad for p in m.parameters()), flush=True)
for bs in (16, 64):
    x = torch.randn(bs,3,320,320, device="xpu:0")
    def step():
        y = m(x)
        ts = list(y.values()) if isinstance(y, dict) else (list(y) if isinstance(y,(list,tuple)) else [y])
        vals=[]
        for t in ts:
            if isinstance(t, dict): vals += [v for v in t.values() if torch.is_tensor(v)]
            elif torch.is_tensor(t): vals.append(t)
        loss = sum(v.float().mean() for v in vals)
        loss.backward(); m.zero_grad()
    for _ in range(3): step()
    torch.xpu.synchronize(); t0=time.time()
    for _ in range(10): step()
    torch.xpu.synchronize(); dt=(time.time()-t0)/10
    print(f"bs={bs} fwd+bwd {dt*1000:.0f} ms/it  {bs/dt:.0f} img/s", flush=True)
    del x
