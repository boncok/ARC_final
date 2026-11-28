# -*- coding: utf-8 -*-
import sys, time
from pathlib import Path
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch  # noqa
from ultralytics import YOLO

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
T = {"gap": 0.0, "step": 0.0, "n": 0}
rows = []
m = YOLO(str(ROOT / "qual_work/q_p2a_best.pt"))

def on_start(tr):
    tr._last_end = time.time()
    n = sum(1 for p in tr.model.parameters() if p.requires_grad)
    print("AMP", tr.amp, "requires_grad_tensors", n, "opt", type(tr.optimizer).__name__, flush=True)

def on_bs(tr):
    now = time.time(); T["gap"] += now - tr._last_end; tr._t0 = now

def on_be(tr):
    now = time.time()
    st = now - tr._t0
    T["step"] += st; T["n"] += 1
    rows.append((T["n"] - 1, round(now - tr._last_end if False else 0, 3), round(st, 3)))
    tr._last_end = now
    if T["n"] <= 8 or T["n"] % 5 == 0:
        print(f"b{T['n']} step={st:.3f}s", flush=True)

m.add_callback("on_train_start", on_start)
m.add_callback("on_train_batch_start", on_bs)
m.add_callback("on_train_batch_end", on_be)
r = m.train(
    data=str(OUT/"work/ds_local/data.yaml"), imgsz=320, epochs=1, batch=64,
    device="xpu:0", workers=0, project=str(OUT/"work/runs"), name="prof3",
    exist_ok=True, fraction=0.25, seed=1, patience=0, plots=False, val=False,
    cache="ram", optimizer="auto", lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3.0,
    scale=0.7, mosaic=0.4, mixup=0.08, erasing=0.15, close_mosaic=20,
    degrees=5.0, translate=0.15, fliplr=0.5, conf=0.01, max_det=100,
)
print("STEPS", [r[2] for r in rows], flush=True)
print(f"TOTAL gap={T['gap']:.1f}s step={T['step']:.1f}s n={T['n']}", flush=True)
