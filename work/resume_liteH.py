# -*- coding: utf-8 -*-
"""Resume q_liteH (400ep from-scratch KD run) from its last.pt to completion."""
import os, sys
from pathlib import Path
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(OUT / "solution/lib"))
sys.path.insert(0, str(OUT / "work"))
os.chdir(OUT)
import xpu_patch  # noqa
import thread_loader
thread_loader.patch_infinite_loader(workers=int(os.environ.get("WORKERS", "6")), prefetch=4)
import lite_head  # noqa  (needed to unpickle DetectLite)
import lite_trainer  # noqa
from ultralytics import YOLO

ckpt = OUT / "work/runs/q_liteH/weights/last.pt"
m = YOLO(str(ckpt))
r = m.train(resume=True, workers=0)
print("TRAIN_DONE", r.save_dir)
print("RESULTS", r.results_dict)
