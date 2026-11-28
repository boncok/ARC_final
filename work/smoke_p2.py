# -*- coding: utf-8 -*-
"""Test 2-epoch run: sandbox-safe (workers=0) P2 training."""
import sys
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa

from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
m = YOLO(str(ROOT / "qual_work/p2/kd6_p2_hp32_init.pt"))
r = m.train(
    data=str(ROOT / "qual_ds_full/data_full.yaml"),
    imgsz=320, epochs=2, batch=64, device="xpu:0", workers=0,
    project=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs",
    name="_smoke_p2", exist_ok=True, seed=1, patience=0, plots=False, val=True,
    cache="ram", optimizer="auto", lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=20, degrees=5.0,
    translate=0.15, fliplr=0.5, conf=0.01, max_det=100, save_period=-1,
)
print("SMOKE_DONE", r.save_dir)
