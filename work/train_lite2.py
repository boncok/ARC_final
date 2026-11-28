# -*- coding: utf-8 -*-
"""Fine-tune round: new cosine schedule from a checkpoint (no head swap needed).

Env: MODEL (init ckpt), EPOCHS, NAME, LR0, SEED, DATA, WORKERS, BOX, CLS, CUSTOM(0/1)
"""
import os, sys
from pathlib import Path
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(OUT / "solution/lib"))
sys.path.insert(0, str(OUT / "work"))
os.chdir(OUT)
import xpu_patch  # noqa
import thread_loader
thread_loader.patch_infinite_loader(workers=int(os.environ.get("WORKERS", "6")), prefetch=4)
import lite_head  # noqa
from ultralytics import YOLO

MODEL = os.environ.get("MODEL", str(OUT / "work/runs/q_liteH/weights/last.pt"))
EPOCHS = int(os.environ.get("EPOCHS", "200"))
NAME = os.environ.get("NAME", "q_liteI")
LR0 = float(os.environ.get("LR0", "0.005"))
SEED = int(os.environ.get("SEED", "4242"))
DATA = os.environ.get("DATA", str(OUT / "work/ds_local/data.yaml"))
CUSTOM = os.environ.get("CUSTOM", "0") == "1"
BOX, CLS = os.environ.get("BOX", "24"), os.environ.get("CLS", "48")
_isz = os.environ.get("IMGSZ", "320")
IMGSZ = [int(x) for x in _isz.split("x")] if "x" in _isz else int(_isz)

m = YOLO(MODEL)
kw = {}
if CUSTOM:
    import lite_trainer
    os.environ["BOX"], os.environ["CLS"] = BOX, CLS
    kw["trainer"] = lite_trainer.LiteDetectionTrainer

r = m.train(
    data=DATA, imgsz=IMGSZ, epochs=EPOCHS, batch=64, device="xpu:0", workers=0,
    project=str(OUT / "work/runs"), name=NAME, exist_ok=True,
    seed=SEED, patience=0, plots=False, val=True, cache="ram",
    optimizer="MuSGD", lr0=LR0, lrf=0.01, cos_lr=True, warmup_epochs=2.0,
    scale=float(os.environ.get("SCALE", "0.7")), mosaic=float(os.environ.get("MOSAIC", "0.4")),
    mixup=float(os.environ.get("MIXUP", "0.08")), erasing=float(os.environ.get("ERASING", "0.15")),
    close_mosaic=int(os.environ.get("CLOSE", "25")), multi_scale=float(os.environ.get("MSCALE", "0.0")),
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
    save_period=10, deterministic=False,
    **kw,
)
print("TRAIN_DONE", r.save_dir)
print("PARAMS", sum(p.numel() for p in (r.model.ema or r.model).parameters()))
print("RESULTS", r.results_dict)
