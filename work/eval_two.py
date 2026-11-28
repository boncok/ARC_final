# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
from ultralytics import YOLO
OUT = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/ds_local/data.yaml"
for w in [r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/p2/kd6_p2_hp32_init.pt",
          r"F:/tele/edge-ai-challenge-2026-lan-2/qual_work/q_p2a_best.pt"]:
    m = YOLO(w)
    r = m.val(data=OUT, imgsz=320, split="val", conf=0.001, iou=0.65, max_det=100, plots=False, verbose=False, rect=False)
    print("EVAL", w.split("/")[-1], round(float(r.box.map50), 4), round(float(r.box.map), 4), flush=True)
