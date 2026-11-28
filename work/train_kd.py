# -*- coding: utf-8 -*-
"""Train the P2-P4 student with LEVEL-ALIGNED distillation from the 20M teacher.

Env:
  MODEL     init checkpoint (default: models/p2s_a.pt soup)
  TEACHER   teacher checkpoint (default: models/teacher_q_m320_best.pt)
  OFFSET    student level offset (default 1 -> student P3/P4 <- teacher P3/P4)
  DIS       distillation weight (default 2.0)
  EPOCHS, NAME, DATA, WORKERS, DET, FRACTION, OPT, LR, BATCH, SAVE_PERIOD
"""
import os, sys
from pathlib import Path

sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import xpu_patch  # noqa
import thread_loader

WORKERS = int(os.environ.get("WORKERS", "6"))
thread_loader.patch_infinite_loader(workers=WORKERS, prefetch=4)

import kd_aligned
OFFSET = int(os.environ.get("OFFSET", "1"))
DIS = float(os.environ.get("DIS", "2.0"))
DISCLS = float(os.environ.get("DISCLS", "0.5"))
DISP2 = float(os.environ.get("DISP2", "0"))
TP2 = int(os.environ.get("TP2", "2"))
if DISP2 > 0:
    import kd_aligned3
    kd_aligned3.install3(offset=OFFSET, dis=DIS, dis_cls=DISCLS, dis_p2=DISP2, t_p2_idx=TP2)
    print(f"[train_kd] P2-level KD enabled dis_p2={DISP2} teacher_layer={TP2}", flush=True)
elif DISCLS > 0:
    import kd_aligned2
    kd_aligned2.install2(offset=OFFSET, dis=DIS, dis_cls=DISCLS)
else:
    kd_aligned.install(offset=OFFSET, dis=DIS)

from ultralytics import YOLO

OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
MODEL = os.environ.get("MODEL", str(OUT / "models/p2s_a.pt"))
TEACHER = os.environ.get("TEACHER", str(OUT / "models/teacher_q_m320_best.pt"))
EPOCHS = int(os.environ.get("EPOCHS", "120"))
NAME = os.environ.get("NAME", "q_kda1")
DATA = os.environ.get("DATA", str(OUT / "work/ds_local/data.yaml"))
FRAC = float(os.environ.get("FRACTION", "1.0"))
DET = os.environ.get("DET", "0") == "1"
OPT = os.environ.get("OPT", "auto")
LR = float(os.environ.get("LR", "0.01"))
BATCH = int(os.environ.get("BATCH", "64"))
SAVE = int(os.environ.get("SAVE_PERIOD", "10"))

print(f"[train_kd] model={MODEL} teacher={TEACHER} offset={OFFSET} dis={DIS} epochs={EPOCHS} opt={OPT} lr={LR}", flush=True)
m = YOLO(MODEL)
TRAINER = None
if os.environ.get("LITE", "0") == "1":
    import lite_head
    lite_head.patch_parse_model(int(os.environ.get("BOX", "24")), int(os.environ.get("CLS", "48")),
                               os.environ.get("BOXDW", "0") == "1")
    print(f"[train_kd] lite head patch active box={os.environ.get('BOX')} cls={os.environ.get('CLS')} "
          f"boxdw={os.environ.get('BOXDW')}", flush=True)
r = m.train(trainer=TRAINER,
    data=DATA, imgsz=320, epochs=EPOCHS, batch=BATCH, device="xpu:0", workers=0,
    project=str(OUT / "work/runs"), name=NAME, exist_ok=True,
    seed=int(os.environ.get("SEED", "4321")), patience=0, plots=False, val=True, cache="ram",
    optimizer=OPT, lr0=LR, lrf=0.01, cos_lr=True, warmup_epochs=2.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=25,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
    save_period=SAVE, deterministic=DET, fraction=FRAC,
    rect=os.environ.get("RECT", "0") == "1",
    distill_model=TEACHER, dis=DIS,
)
print("TRAIN_DONE", r.save_dir)
print("RESULTS", r.results_dict)
