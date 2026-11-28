# -*- coding: utf-8 -*-
"""BƯỚC 05: Sweep ngưỡng confidence cho mAP

Pipeline Edge AI Challenge 2026 - vòng loại (7 lớp, ảnh 320x240).
Chạy:  <python> QUALIFIER_SOLUTION/scripts/05_sweep_q.py
"""
"""Confidence / NMS sweep for the qualifier detector on the clean val subset."""
import argparse, sys
from pathlib import Path

import numpy as np

# --- đường dẫn (portable: tính từ vị trí file, không hard-code) -------------
SOL = Path(__file__).resolve().parents[1]      # thư mục QUALIFIER_SOLUTION
DATA = Path(__import__("os").environ.get("LAN2_DATA") or (SOL.parent / "data"))                              # thư mục ...-qualifiers (train/, test/)
WORK = SOL                                     # nơi ghi dataset / runs / results
DS = SOL / "dataset"                              # dataset YOLO đã chia (bước 01)
sys.path.insert(0, str(SOL / "lib"))
import detlib  # noqa: F401
sys.path.insert(0, str(SOL / "scripts"))
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("eval_q", Path(__file__).resolve().parent / "04_eval_q.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
load_gt, evaluate = _m.load_gt, _m.evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[448])
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--clean", type=int, default=1)
    ap.add_argument("--max_det", type=int, default=100)
    a = ap.parse_args()

    gt = load_gt(DS / "images/val", DS / "labels/val")
    if a.clean:
        keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
        gt = {k: v for k, v in gt.items() if k in keep}

    preds = []
    for i, w in enumerate(a.models):
        ms = a.imgsz[i] if len(a.imgsz) > 1 else a.imgsz[0]
        print("predict", Path(w).parent.parent.name, "@", ms, flush=True)
        preds.append(detlib.predict_dir(w, DS / "images/val", imgsz=ms, conf=0.001,
                                        iou=0.7, tta=bool(a.tta), max_det=300))
    if len(preds) == 1:
        base = preds[0]
    else:
        base = {}
        for k in gt:
            ps = [p[k] for p in preds if k in p]
            bs = np.concatenate([p["boxes"] for p in ps])
            sc = np.concatenate([p["scores"] for p in ps])
            cl = np.concatenate([p["cls"] for p in ps])
            base[k] = detlib.nms(bs, sc, cl, iou_thr=0.55)

    print(f"\n{'conf':>7} {'maxdet':>7} {'boxes':>8}   mAP50    mAP50-95")
    for conf in (0.001, 0.005, 0.01, 0.03, 0.1, 0.25):
        for md in (100,):
            f = {}
            nb = 0
            for k, d in base.items():
                m = d["scores"] >= conf
                b, s, c = d["boxes"][m], d["scores"][m], d["cls"][m]
                o = np.argsort(-s)[:md]
                f[k] = {"boxes": b[o], "scores": s[o], "cls": c[o]}
                nb += len(o)
            a50, a5095, _ = evaluate(f, gt)
            print(f"{conf:7.3f} {md:7d} {nb:8d}   {a50:.4f}   {a5095:.4f}")


if __name__ == "__main__":
    main()
