# -*- coding: utf-8 -*-
"""Fine-tune liteC with ReLU6 activations (int8-friendly) + v20 distillation.

Start from the shipped q_v20e detector (same weights, activations swapped), then
distil against the SiLU teacher so the student re-learns its function with
bounded [0, 6] activations: per-tensor int8 activation quantisation gets a
6/255 step instead of ~120/255, which is the root cause of the int8 mAP gap.

Env: EPOCHS LR0 NAME SMOKE SEED DATA MODEL TEACHER (defaults below).
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "work"))
sys.path.insert(0, str(ROOT / "work/q_relu6"))
os.chdir(ROOT)
import xpu_patch  # noqa: F401
import thread_loader

thread_loader.patch_infinite_loader(workers=int(os.environ.get("WORKERS", "6")), prefetch=4)
import lite_head

lite_head.patch_parse_model(40, 80, True)

import kd_v20

DIS = float(os.environ.get("DIS", "2.0"))
DISCLS = float(os.environ.get("DISCLS", "2.0"))
DISP2 = float(os.environ.get("DISP2", "0.5"))
kd_v20.install(offset=1, dis=DIS, dis_cls=DISCLS, dis_p2=DISP2, t_p2_idx=2)

from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv

# The trainer REBUILDS the student from its yaml, so the class default must be
# ReLU6 or the rebuilt model silently goes back to SiLU. The teacher is loaded
# from its checkpoint (pickled modules) and keeps SiLU.
Conv.default_act = nn.ReLU6(inplace=True)


def to_relu6(model):
    relu = nn.ReLU6(inplace=True)
    n = [0]

    def walk(module):
        for name, child in module.named_children():
            if isinstance(child, nn.SiLU):
                setattr(module, name, relu)
                n[0] += 1
            else:
                walk(child)

    walk(model)
    left = sum(1 for m in model.modules() if isinstance(m, Conv) and isinstance(m.act, nn.SiLU))
    assert left == 0, (n[0], left)
    return n[0]


MODEL = os.environ.get("MODEL", str(ROOT / "work/q_relu6/relu6_init.pt"))
TEACHER = os.environ.get("TEACHER", str(ROOT / "models/teacher_q_m320_best.pt"))
EPOCHS = int(os.environ.get("EPOCHS", "60"))
NAME = os.environ.get("NAME", "relu6a")
DATA = os.environ.get("DATA", str(ROOT / "work/ds_local/data.yaml"))
LR0 = float(os.environ.get("LR0", "0.006"))
SEED = int(os.environ.get("SEED", "2024"))
SMOKE = os.environ.get("SMOKE", "0") == "1"

y = YOLO(MODEL)
nrep = to_relu6(y.model)
p = sum(x.numel() for x in y.model.parameters())
print(f"[relu6] model={MODEL} activations swapped={nrep} params={p}", flush=True)
assert p <= 200_000, p

kw = {}
ep, name = EPOCHS, NAME
save = int(os.environ.get("SAVE_PERIOD", "10"))
if SMOKE:
    ep, name, save = 2, NAME + "_smoke", -1
    kw.update(fraction=0.15)

r = y.train(
    data=DATA, imgsz=320, epochs=ep, batch=int(os.environ.get("BATCH", "64")), device="xpu:0", workers=0,
    project=str(ROOT / "work/runs/q_relu6"), name=name, exist_ok=True,
    seed=SEED, patience=0, plots=False, val=True, cache="ram",
    optimizer="MuSGD", lr0=LR0, lrf=0.01, cos_lr=True, warmup_epochs=1.0,
    scale=0.7, mosaic=0.5, mixup=0.1, close_mosaic=min(20, max(5, ep // 3)),
    multi_scale=0.0, degrees=5.0, translate=0.15, fliplr=0.5,
    conf=0.01, max_det=100, save_period=save, deterministic=False,
    distill_model=TEACHER, dis=DIS,
    **kw,
)
print("TRAIN_DONE", r.save_dir)
print("RESULTS", r.results_dict)

best = Path(r.save_dir) / "weights" / "best.pt"
if best.exists():
    ck = torch.load(str(best), map_location="cpu", weights_only=False)
    mm = ck["model"] if isinstance(ck, dict) else ck
    n_silu = sum(1 for x in mm.modules() if isinstance(x, nn.SiLU))
    n_relu6 = sum(1 for x in mm.modules() if isinstance(x, nn.ReLU6))
    print(f"[relu6] saved best.pt: SiLU={n_silu} ReLU6={n_relu6}")
    assert n_silu == 0 and n_relu6 > 0, "trainer rebuilt the model with SiLU!"
