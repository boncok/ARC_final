# -*- coding: utf-8 -*-
"""Level-aligned KD (P3/P4 features + class logits + P2/4 backbone term) for the P2-P4 lite student.

Env: MODEL, EPOCHS, NAME, LR0, SEED, DATA, WORKERS, BATCH, FRAC, TEACHER,
     KD_DIS (feature weight), KD_CLS, KD_P2, T_P2_IDX, SMOKE(0/1)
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
import kd_aligned3
from ultralytics import YOLO

SMOKE = os.environ.get("SMOKE", "0") == "1"
MODEL = os.environ.get("MODEL", str(OUT / "work/soups/soup_v18.pt"))
EPOCHS = int(os.environ.get("EPOCHS", "2" if SMOKE else "300"))
NAME = os.environ.get("NAME", "kd3_smoke" if SMOKE else "q_kd3b")
LR0 = float(os.environ.get("LR0", "0.006"))
SEED = int(os.environ.get("SEED", "5150"))
BATCH = int(os.environ.get("BATCH", "64"))
DATA = os.environ.get("DATA", str(OUT / ("work/ds_all/data.yaml" if not SMOKE else "work/ds_local/data.yaml")))
FRAC = float(os.environ.get("FRAC", "0.02" if SMOKE else "1.0"))
TEACHER = os.environ.get("TEACHER", str(OUT / "models/teacher_q_m320_best.pt"))

install = kd_aligned3.install3(
    offset=1,
    dis=float(os.environ.get("KD_DIS", "2.0")),
    dis_cls=float(os.environ.get("KD_CLS", "0.5")),
    dis_p2=float(os.environ.get("KD_P2", "1.0")),
    t_p2_idx=int(os.environ.get("T_P2_IDX", "2")),
)
print("[kd3] installed", install, flush=True)

m = YOLO(MODEL)
r = m.train(
    data=DATA, imgsz=320, epochs=EPOCHS, batch=BATCH, device="xpu:0", workers=0,
    project=str(OUT / "work/runs"), name=NAME, exist_ok=True,
    seed=SEED, patience=0, plots=False, val=True, cache="ram" if not SMOKE else False,
    optimizer="MuSGD", lr0=LR0, lrf=0.01, cos_lr=True, warmup_epochs=2.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=25,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
    save_period=10, deterministic=False, fraction=FRAC,
    distill_model=TEACHER, dis=float(os.environ.get("KD_DIS", "2.0")),
)
print("TRAIN_DONE", r.save_dir)
print("RESULTS", r.results_dict)
