# -*- coding: utf-8 -*-
import sys, os
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
bs = int(os.environ.get("BS", "64"))
frac = float(os.environ.get("FRAC", "0.25"))
m = YOLO(str(ROOT / "qual_work/q_p2a_best.pt"))
r = m.train(
    data=str(ROOT / "FINAL_VONG_LOAI/work/ds_local/data.yaml"),
    imgsz=320, epochs=1, batch=bs, device="xpu:0", workers=0,
    project=str(OUT / "work/runs"), name=f"bt{bs}", exist_ok=True,
    fraction=frac, seed=1, patience=0, plots=False, val=False, cache="ram",
    optimizer="auto", lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=20,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
)
print("DONE", r.save_dir)
