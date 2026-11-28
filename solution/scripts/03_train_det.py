# -*- coding: utf-8 -*-
"""BƯỚC 03: Huấn luyện detector YOLO11 (XPU, batch/VRAM-aware)

Pipeline Edge AI Challenge 2026 - vòng loại (7 lớp, ảnh 320x240).
Chạy:  <python> QUALIFIER_SOLUTION/scripts/03_train_det.py
"""
"""Generic YOLO training entry point with the competition's tuned augmentation recipe."""
import argparse, os, sys
from pathlib import Path

# --- đường dẫn (portable: tính từ vị trí file, không hard-code) -------------
SOL = Path(__file__).resolve().parents[1]      # thư mục QUALIFIER_SOLUTION
DATA = Path(__import__("os").environ.get("LAN2_DATA") or (SOL.parent / "data"))                              # thư mục ...-qualifiers (train/, test/)
WORK = SOL                                     # nơi ghi dataset / runs / results
DEFAULT_DATA = SOL / "dataset" / "data.yaml"
sys.path.insert(0, str(SOL / "lib"))
import xpu_patch  # noqa: F401  (CPU NMS; huge val speedup on Intel Arc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.0)   # 0 -> auto
    ap.add_argument("--scale", type=float, default=0.9)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--mixup", type=float, default=0.15)
    ap.add_argument("--erasing", type=float, default=0.3)
    ap.add_argument("--close_mosaic", type=int, default=20)
    ap.add_argument("--degrees", type=float, default=5.0)
    ap.add_argument("--multi_scale", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="xpu:0")
    ap.add_argument("--project", default=str(SOL / "runs"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val_conf", type=float, default=0.01,
                    help="conf for training-time validation (0.01 keeps mAP ~identical, "
                         "cuts NMS candidates ~10x on a 1024px val set)")
    ap.add_argument("--max_det", type=int, default=100)
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic algorithms (slower on some XPU kernels)")
    ap.add_argument("--cache", default="ram")
    ap.add_argument("--extra", default="")   # "k=v,k=v"
    a = ap.parse_args()

    from ultralytics import YOLO
    kw = dict(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
              workers=a.workers, project=a.project, name=a.name, exist_ok=True,
              seed=a.seed, deterministic=a.deterministic, patience=a.patience, plots=False,
              val=True, cache=a.cache, scale=a.scale, mosaic=a.mosaic, mixup=a.mixup,
              erasing=a.erasing, close_mosaic=a.close_mosaic, degrees=a.degrees,
              multi_scale=a.multi_scale, cos_lr=True, warmup_epochs=3.0,
              hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.15, fliplr=0.5, fliplr_detect=True,
              conf=a.val_conf, max_det=a.max_det)
    if a.lr0 > 0:
        kw["lr0"] = a.lr0
    if a.extra:
        for kv in a.extra.split(","):
            k, v = kv.split("=")
            kw[k] = eval(v) if v.replace(".", "").replace("-", "").isdigit() else v
    kw = {k: v for k, v in kw.items() if k != "fliplr_detect"}
    if a.resume:
        kw["resume"] = True
    m = YOLO(a.model)
    r = m.train(**kw)
    best = Path(r.save_dir) / "weights" / "best.pt"
    print("BEST_WEIGHTS", best, best.exists())
    try:
        print("FINAL", r.results_dict)
    except Exception:
        pass


if __name__ == "__main__":
    main()
