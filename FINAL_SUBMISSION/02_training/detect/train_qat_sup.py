# -*- coding: utf-8 -*-
"""Supervised QAT-from-scratch: ReLU6 liteC, fake-quant ON during the whole run.

Starts from work/q_relu6/relu6_init.pt (champion weights, activations swapped to
ReLU6, accuracy collapsed), then trains with the normal ultralytics detection
loss + v20 distillation while every Conv sees int8 fake-quant (input, per-channel
weights, post-activation output). Observers calibrate on a few batches at
train start, then freeze. The saved checkpoint is unwrapped (plain ReLU6 model).

Env: EPOCHS LR0 BATCH MODEL TEACHER NAME SMOKE
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
for p in ("02_training/detect", "02_training/quantize"):
    sys.path.insert(0, str(ROOT / p))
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

Conv.default_act = nn.ReLU6(inplace=True)
import qat_sup
from ultralytics.nn.tasks import BaseModel

_orig_bm_fuse = BaseModel.fuse


def _bm_fuse_safe(self, *a, **k):
    if any(isinstance(m, qat_sup.QInner) for m in self.modules()):
        return self
    return _orig_bm_fuse(self, *a, **k)


BaseModel.fuse = _bm_fuse_safe

MODEL = os.environ.get("MODEL", str(ROOT / "02_training/detect/relu6_init.pt"))
TEACHER = os.environ.get("TEACHER", str(ROOT / "02_training/models/teacher_q_m320_best.pt"))
EPOCHS = int(os.environ.get("EPOCHS", "120"))
NAME = os.environ.get("NAME", "qatsup")
DATA = os.environ.get("DATA", str(ROOT / "01_dataset/data_ds_local.yaml"))
LR0 = float(os.environ.get("LR0", "0.006"))
SEED = int(os.environ.get("SEED", "2024"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
CALIB_BATCHES = int(os.environ.get("CALIB_BATCHES", "20"))
OUT = os.environ.get("OUT", str(ROOT / "02_training/models/qat_stage.pt"))
_IMGSZ = os.environ.get("IMGSZ", "320")
IMGSZ = [int(v) for v in _IMGSZ.lower().split("x")] if "x" in _IMGSZ.lower() else int(_IMGSZ)

y = YOLO(MODEL)
nrep = sum(1 for m in y.model.modules() if isinstance(m, nn.SiLU))
p = sum(x.numel() for x in y.model.parameters())
print(f"[QATS] model={MODEL} silu={nrep} params={p}", flush=True)
assert p <= 200_000, p


def on_train_start(trainer):
    def student(m):
        return getattr(m, "student_model", m)
    m_st = student(trainer.model)
    e_st = student(trainer.ema.ema) if getattr(trainer, "ema", None) is not None else None
    n1 = qat_sup.wrap_model(m_st)
    n2 = qat_sup.wrap_model(e_st) if e_st is not None else 0
    print(f"[QATS] wrapped student convs model={n1} ema={n2}; calibrating {CALIB_BATCHES} batches", flush=True)
    trainer.model.train()
    nb = 0
    with torch.no_grad():
        for batch in trainer.train_loader:
            batch = trainer.preprocess_batch(batch)
            trainer.model(batch["img"])
            nb += 1
            if nb >= CALIB_BATCHES:
                break
    qat_sup.freeze(m_st)
    if e_st is not None:
        qat_sup.sync_obs(m_st, e_st)
    print(f"[QATS] observers frozen after {nb} batches", flush=True)


y.add_callback("on_train_start", on_train_start)

kw = {}
ep, name = EPOCHS, NAME
if SMOKE:
    ep, name = 1, NAME + "_smoke"
    kw.update(fraction=0.02)

r = y.train(
    data=DATA, imgsz=IMGSZ, epochs=ep, batch=int(os.environ.get("BATCH", "48")), device="xpu:0", workers=0,
    project=str(ROOT / "work/runs/q_relu6"), name=name, exist_ok=True,
    seed=SEED, patience=0, plots=False, val=True, cache="ram",
    optimizer="MuSGD", lr0=LR0, lrf=0.01, cos_lr=True, warmup_epochs=1.0,
    scale=0.7, mosaic=0.5, mixup=0.1, close_mosaic=min(20, max(5, ep // 3)),
    multi_scale=0.0, degrees=5.0, translate=0.15, fliplr=0.5,
    conf=0.01, max_det=100, save_period=-1, deterministic=False,
    distill_model=TEACHER, dis=DIS,
    **kw,
)
print("TRAIN_DONE", r.save_dir, flush=True)
print("RESULTS", r.results_dict, flush=True)

best = Path(str(os.environ.get("PICK", "best")) and (Path(r.save_dir) / "weights" / (os.environ.get("PICK", "best") + ".pt")))
if best.exists():
    ck = torch.load(str(best), map_location="cpu", weights_only=False)
    mm = ck.get("ema") or ck.get("model")
    mm = getattr(mm, "student_model", mm)
    qat_sup.unwrap(mm)
    for mod in mm.modules():
        mod._forward_hooks.clear()
    mm.float()
    out = Path(OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": mm, "train_args": {}, "date": None, "epoch": -1,
                "best_fitness": None, "train_metrics": {}}, str(out))
    n_q = sum(1 for m in mm.modules() if isinstance(m, qat_sup.QInner) or isinstance(m, qat_sup.QAct))
    print(f"[QATS] saved unwrapped {out} (left qat modules: {n_q})", flush=True)
