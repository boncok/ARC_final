# -*- coding: utf-8 -*-
import sys, time, yaml
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import xpu_patch  # noqa
import torch
from ultralytics import YOLO
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import ModelEMA

OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
args = IterableSimpleNamespace(**yaml.safe_load(open(OUT/"work/runs/q_p2d/args.yaml", encoding="utf-8")))
data = check_det_dataset(str(OUT/"work/ds_local/data.yaml"))
ds = YOLODataset(img_path=data["train"], data=data, imgsz=320, cache="ram", augment=False, hyp=args, rect=False, stride=16, task="detect")
print("ds", len(ds), flush=True)
batch = ds.collate_fn([ds[i] for i in range(64)])
batch["img"] = batch["img"].to("xpu:0").float() / 255
for k in ("cls", "bboxes", "batch_idx"):
    batch[k] = batch[k].to("xpu:0")
print({k: (v.shape if torch.is_tensor(v) else v) for k, v in batch.items() if k != "im_file"}, flush=True)

m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt").model.to("xpu:0")
m.train()
m.hyp = args
m.args = args
for p in m.parameters(): p.requires_grad_(True)
opt = torch.optim.AdamW(m.parameters(), lr=0.001)
ema = ModelEMA(m)

def step():
    loss, items = m.loss(batch)
    loss.sum().backward()
    opt.step(); opt.zero_grad()
    ema.update(m)

for _ in range(3): step()
torch.xpu.synchronize(); t0=time.time()
for _ in range(10): step()
torch.xpu.synchronize(); dt=(time.time()-t0)/10
print(f"loss+opt+ema bs64: {dt*1000:.0f} ms/it", flush=True)

def step_noema():
    loss, items = m.loss(batch)
    loss.sum().backward()
    opt.step(); opt.zero_grad()
ema.enabled = False
for _ in range(3): step_noema()
torch.xpu.synchronize(); t0=time.time()
for _ in range(10): step_noema()
torch.xpu.synchronize(); dt=(time.time()-t0)/10
print(f"loss+opt (no ema) bs64: {dt*1000:.0f} ms/it", flush=True)
