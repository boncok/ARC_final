# -*- coding: utf-8 -*-
import sys, time
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
import torch
from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
T = {}

def acc(k, t):
    T[k] = T.get(k, 0.0) + t

def on_start(tr):
    fw = tr.model.forward
    def w_fw(*a, **k):
        t = time.perf_counter(); r = fw(*a, **k); acc("forward", time.perf_counter()-t); return r
    tr.model.forward = w_fw
    pb = tr.preprocess_batch
    def w_pb(b):
        t = time.perf_counter(); r = pb(b); acc("pre", time.perf_counter()-t); return r
    tr.preprocess_batch = w_pb
    ost = tr.optimizer_step
    def w_ost(*a, **k):
        t = time.perf_counter(); r = ost(*a, **k); acc("opt+ema", time.perf_counter()-t); return r
    tr.optimizer_step = w_ost
    eu = tr.ema.update
    def w_eu(*a, **k):
        t = time.perf_counter(); r = eu(*a, **k); acc("ema", time.perf_counter()-t); return r
    tr.ema.update = w_eu
    ob = torch.Tensor.backward
    def w_b(self, *a, **k):
        t = time.perf_counter(); r = ob(self, *a, **k); acc("backward", time.perf_counter()-t); return r
    torch.Tensor.backward = w_b

m = YOLO(str(ROOT / "qual_work/q_p2a_best.pt"))
m.add_callback("on_train_start", on_start)
r = m.train(
    data=str(OUT/"work/ds_local/data.yaml"), imgsz=320, epochs=1, batch=64,
    device="xpu:0", workers=0, project=str(OUT/"work/runs"), name="prof2",
    exist_ok=True, fraction=0.25, seed=1, patience=0, plots=False, val=False,
    cache="ram", optimizer="auto", lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=20,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
)
print("TIMES", {k: round(v, 2) for k, v in sorted(T.items())}, flush=True)
