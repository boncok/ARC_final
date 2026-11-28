# -*- coding: utf-8 -*-
import sys, time, yaml, statistics
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import xpu_patch  # noqa
from concurrent.futures import ThreadPoolExecutor

from ultralytics.utils import IterableSimpleNamespace
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
args = IterableSimpleNamespace(**yaml.safe_load(open(OUT/"work/runs/q_p2d/args.yaml", encoding="utf-8")))
data = check_det_dataset(args.data)
ds = YOLODataset(img_path=data["train"], data=data, imgsz=args.imgsz, cache=args.cache,
                 augment=True, hyp=args, rect=False, stride=16, task="detect")
print("dataset", len(ds), "cache", args.cache, flush=True)

idx = list(range(len(ds)))
for i in idx[:3]:
    ds[i]

t0=time.time()
for i in idx[:20]:
    ds[i]
t1=time.time()
print(f"sequential: {(t1-t0)/20*1000:.1f} ms/item", flush=True)

# threaded like the loader: batches of 64, 6 workers
bs=64
ex=ThreadPoolExecutor(max_workers=6)
b0=time.time()
for start in range(0, 640, bs):
    futs=[ex.submit(ds.__getitem__, j) for j in idx[start:start+bs]]
    [f.result() for f in futs]
b1=time.time()
print(f"threads6: {(b1-b0)/640*1000:.1f} ms/item  ({(b1-b0)/(640/bs):.2f} s/batch)", flush=True)
ex.shutdown()

# GPU fwd/bwd
import torch
from ultralytics import YOLO
m = YOLO(str(ROOT/"qual_work/q_p2a_best.pt")).model.to("xpu:0")
m.train()
x = torch.randn(bs,3,320,320, device="xpu:0")
for _ in range(3):
    y=m(x); loss=sum(t.float().mean() for t in (y[0] if isinstance(y,(list,tuple)) else [y]))
    loss.backward(); m.zero_grad()
torch.xpu.synchronize()
t2=time.time()
for _ in range(10):
    y=m(x); loss=sum(t.float().mean() for t in (y[0] if isinstance(y,(list,tuple)) else [y]))
    loss.backward(); m.zero_grad()
torch.xpu.synchronize()
t3=time.time()
print(f"gpu fwd+bwd: {(t3-t2)/10*1000:.0f} ms/it", flush=True)
