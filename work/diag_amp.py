# -*- coding: utf-8 -*-
import sys, time, yaml
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import xpu_patch  # noqa
import torch
from torch.amp import autocast, GradScaler
from ultralytics import YOLO
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
args = IterableSimpleNamespace(**yaml.safe_load(open(OUT/"work/runs/q_p2d/args.yaml", encoding="utf-8")))
data = check_det_dataset(str(OUT/"work/ds_local/data.yaml"))
ds = YOLODataset(img_path=data["train"], data=data, imgsz=320, cache="ram", augment=False, hyp=args, rect=False, stride=16, task="detect")
batch = ds.collate_fn([ds[i] for i in range(64)])
batch["img"] = batch["img"].to("xpu:0").float() / 255
for k in ("cls", "bboxes", "batch_idx"): batch[k] = batch[k].to("xpu:0")

m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt").model.to("xpu:0")
m.train(); m.hyp = args; m.args = args
for p in m.parameters(): p.requires_grad_(True)
opt = torch.optim.AdamW(m.parameters(), lr=0.001)

def run(tag, amp_dtype):
    scaler = GradScaler("xpu", enabled=amp_dtype is not None)
    def step():
        with autocast("xpu", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, items = m.loss(batch)
            l = loss.sum()
        scaler.scale(l).backward()
        scaler.step(opt); scaler.update(); opt.zero_grad()
    for _ in range(2): step()
    torch.xpu.synchronize(); t0=time.time()
    for _ in range(6): step()
    torch.xpu.synchronize(); dt=(time.time()-t0)/6
    print(f"{tag}: {dt*1000:.0f} ms/it", flush=True)

run("no-amp", None)
run("fp16", torch.float16)
run("bf16", torch.bfloat16)
