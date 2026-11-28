# -*- coding: utf-8 -*-
"""q_p2d: long P2-P4 run (240 ep) from KD-transfer init, fresh schedule.
Muc tieu: tao checkpoint da dang de soup 3-4 muc voi p2a_best / p2s_a.
Env: EPOCHS, NAME, DATA, WORKERS, DET (0/1), FRACTION
"""
import os, sys
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import xpu_patch  # noqa
import thread_loader

WORKERS = int(os.environ.get("WORKERS", "6"))
thread_loader.patch_infinite_loader(workers=WORKERS, prefetch=4)

from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
DET = os.environ.get("DET", "0") == "1"
EPOCHS = int(os.environ.get("EPOCHS", "240"))
NAME = os.environ.get("NAME", "q_p2d")
DATA = os.environ.get("DATA", str(OUT / "work/ds_local/data.yaml"))
FRAC = float(os.environ.get("FRACTION", "1.0"))

m = YOLO(str(ROOT / "qual_work/p2/kd6_p2_hp32_init.pt"))
r = m.train(
    data=DATA,
    imgsz=320, epochs=EPOCHS, batch=64, device="xpu:0", workers=0,
    project=str(OUT / "work/runs"), name=NAME, exist_ok=True,
    seed=1234, patience=0, plots=False, val=True, cache="ram",
    optimizer="auto", lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=20,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
    save_period=10, deterministic=DET, fraction=FRAC,
)
print("TRAIN_DONE", r.save_dir)
print("RESULTS", r.results_dict)
