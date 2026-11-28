# -*- coding: utf-8 -*-
import sys, time, yaml
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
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
print("img", tuple(batch["img"].shape), "n_boxes", batch["bboxes"].shape[0], flush=True)

m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt").model.to("xpu:0")
m.train(); m.hyp = args; m.args = args
for p in m.parameters(): p.requires_grad_(True)
opt = torch.optim.AdamW(m.parameters(), lr=0.001)
scaler = GradScaler("xpu", enabled=True)

def bench(tag, fn, n=4):
    for _ in range(2): fn()
    torch.xpu.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.xpu.synchronize()
    print(f"{tag}: {(time.perf_counter()-t0)/n*1000:.0f} ms/it", flush=True)

def fwd():
    with autocast("xpu", dtype=torch.float16, enabled=True):
        return m(batch)[0].sum()

def full():
    l = fwd()
    scaler.scale(l).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
    scaler.step(opt); scaler.update(); opt.zero_grad()

torch.use_deterministic_algorithms(False)
bench("no-det full", full)
torch.use_deterministic_algorithms(True, warn_only=True)
bench("det full", full)
torch.use_deterministic_algorithms(True, warn_only=True)
bench("det fwd-only", fwd)
