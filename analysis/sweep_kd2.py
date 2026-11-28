# -*- coding: utf-8 -*-
"""Sweep hậu xử lý cho model 197k (q_kd2) trên val sạch.

Cache raw predictions 1 lần rồi quét: conf, NMS IoU toàn cục, NMS IoU theo lớp,
max_det. Mục tiêu: tìm cấu hình hợp lệ (320, không TTA) cho điểm mAP50 cao nhất.
"""
import argparse, importlib.util, json, sys
from pathlib import Path

import numpy as np

SOL = Path(__file__).resolve().parents[1] / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "lib"))
import detlib

spec = importlib.util.spec_from_file_location("eval_q", SOL / "scripts/04_eval_q.py")
eval_q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_q)

DS = SOL / "dataset"
CLASSES = eval_q.CLASSES
CACHE = Path(r"F:\tele\edge-ai-challenge-2026-lan-2\qual_work\predcache_val_kd2.npz")
_cache_override = None


def load_cache(weights, cache=None):
    CACHE_ = Path(cache) if cache else CACHE
    if CACHE_.exists():
        z = np.load(CACHE_, allow_pickle=True)
        names = list(z["names"])
        return {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    pred = detlib.predict_dir(weights, DS / "images/val", imgsz=320, conf=0.0005, iou=0.9,
                              tta=False, max_det=300)
    names = sorted(pred)
    np.savez_compressed(CACHE_, names=np.array(names),
                        **{f"{n}|b": pred[n]["boxes"] for n in names},
                        **{f"{n}|s": pred[n]["scores"] for n in names},
                        **{f"{n}|c": pred[n]["cls"] for n in names})
    return pred


def apply(pred, conf=0.001, iou_default=0.7, iou_per_class=None, max_det=100, class_conf=None):
    out = {}
    for name, d in pred.items():
        b, s, c = d["boxes"], d["scores"], d["cls"]
        keep_all = []
        for cl in np.unique(c):
            m = c == cl
            thr = (class_conf or {}).get(int(cl), conf)
            mm = m & (s >= thr)
            if not mm.any():
                continue
            iou = (iou_per_class or {}).get(int(cl), iou_default)
            r = detlib.nms(b[mm], s[mm], c[mm], iou_thr=iou)
            if len(r["scores"]):
                keep_all.append((r["boxes"], r["scores"], r["cls"]))
        if not keep_all:
            out[name] = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, dtype=int)}
            continue
        bb = np.concatenate([k[0] for k in keep_all])
        ss = np.concatenate([k[1] for k in keep_all])
        cc = np.concatenate([k[2] for k in keep_all])
        if len(ss) > max_det:
            o = np.argsort(-ss)[:max_det]
            bb, ss, cc = bb[o], ss[o], cc[o]
        out[name] = {"boxes": bb, "scores": ss, "cls": cc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=r"F:\tele\edge-ai-challenge-2026-lan-2\work\runs\q_kd2\weights\best.pt")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()

    gt = eval_q.load_gt(DS / "images/val", DS / "labels/val")
    keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}
    npos = sum(len(g["boxes"]) for g in gt.values())
    print(f"clean val: {len(gt)} imgs / {npos} boxes")

    pred = load_cache(a.weights, a.cache)
    pred = {k: v for k, v in pred.items() if k in gt}
    raw = sum(len(v["scores"]) for v in pred.values())
    print(f"raw dets @conf .0005 iou .9: {raw} ({raw/len(pred):.1f}/img)")

    rows = []

    def run(tag, **kw):
        p = apply(pred, **kw)
        ap50, ap5095, _ = eval_q.evaluate(p, gt)
        n = sum(len(v["scores"]) for v in p.values())
        rows.append((ap50, ap5095, tag, n))
        print(f"{tag:52s} mAP50={ap50:.4f} mAP50-95={ap5095:.4f} boxes={n}")
        return ap50

    print("\n--- NMS IoU global ---")
    for iou in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        run(f"iou={iou:.2f} conf=.001 det=100", conf=0.001, iou_default=iou, max_det=100)

    print("\n--- conf ---")
    for cf in (0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2):
        run(f"conf={cf} iou=.65 det=100", conf=cf, iou_default=0.65, max_det=100)

    print("\n--- max_det ---")
    for md in (30, 50, 100, 200, 300):
        run(f"conf=.001 iou=.65 det={md}", conf=0.001, iou_default=0.65, max_det=md)

    rows.sort(reverse=True)
    print("\nTOP 5:")
    for ap50, ap5095, tag, n in rows[:5]:
        print(f"  {tag:52s} {ap50:.4f} / {ap5095:.4f} ({n} box)")


if __name__ == "__main__":
    main()
