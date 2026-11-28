# -*- coding: utf-8 -*-
"""Kiểm định chống overfit cho cấu hình hậu xử lý theo lớp.

Cấu hình per-class được fit trên 320 ảnh val sạch với ~55 tổ hợp/lớp ⇒ có nguy cơ
chọn phải nhiễu. Ta chia val sạch làm 2 nửa (A/B), fit trên A và đo trên B rồi
đảo lại. So sánh với cấu hình toàn cục cố định (conf .0005 / iou .65).
"""
import importlib.util, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\tele\edge-ai-challenge-2026-lan-2")
Q = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(Q / "lib"))
import detlib

spec = importlib.util.spec_from_file_location("eval_q", Q / "scripts/04_eval_q.py")
eq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eq)

DS = Q / "dataset"
CACHE = ROOT / "qual_work/predcache_val_kd2.npz"


def ap50_for_class(pred, gt, c, conf, iou, sx=1.0, sy=1.0):
    dets = []
    for name, d in pred.items():
        if name not in gt:
            continue
        m = (d["cls"] == c) & (d["scores"] >= conf)
        if not m.any():
            continue
        r = detlib.nms(d["boxes"][m], d["scores"][m], np.full(int(m.sum()), c), iou_thr=iou)
        if not len(r["scores"]):
            continue
        bb = r["boxes"].copy()
        if sx != 1.0 or sy != 1.0:
            cx = (bb[:, 0] + bb[:, 2]) / 2
            cy = (bb[:, 1] + bb[:, 3]) / 2
            hw = (bb[:, 2] - bb[:, 0]) / 2 * sx
            hh = (bb[:, 3] - bb[:, 1]) / 2 * sy
            bb = np.stack([cx - hw, cy - hh, cx + hw, cy + hh], 1)
        for b2, s2 in zip(bb, r["scores"]):
            dets.append((float(s2), (b2, name)))
    npos = sum(int((g["cls"] == c).sum()) for g in gt.values())
    if npos == 0:
        return None
    if not dets:
        return 0.0
    dets.sort(key=lambda t: -t[0])
    used = {n: np.zeros(len(g["boxes"]), bool) for n, g in gt.items()}
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for i, (s, (box, name)) in enumerate(dets):
        g = gt[name]
        m = g["cls"] == c
        gb = g["boxes"][m]
        if len(gb) == 0:
            fp[i] = 1
            continue
        ov = detlib.iou_matrix(np.array([box]), gb)[0]
        j = int(np.argmax(ov))
        if ov[j] >= 0.5 and not used[name][np.where(m)[0][j]]:
            tp[i] = 1
            used[name][np.where(m)[0][j]] = True
        else:
            fp[i] = 1
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / npos
    prec = tpc / np.clip(tpc + fpc, 1e-9, None)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def fit_class(pred, gt, c):
    best = (-1, 0.0005, 0.65, 1.0, 1.0)
    for conf in (0.0005, 0.001, 0.003):
        for iou in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            v = ap50_for_class(pred, gt, c, conf, iou)
            if v is not None and v > best[0]:
                best = (v, conf, iou, 1.0, 1.0)
    cf, iu = best[1], best[2]
    for sx in (0.94, 0.97, 1.03):
        for sy in (0.94, 0.97, 1.03):
            v = ap50_for_class(pred, gt, c, cf, iu, sx, sy)
            if v is not None and v > best[0]:
                best = (v, cf, iu, sx, sy)
    return best[1:]


def main():
    gt = eq.load_gt(DS / "images/val", DS / "labels/val")
    keep = {l.strip() for l in (Q / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}

    z = np.load(CACHE, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    pred = {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    allk = sorted(k for k in pred if k in gt)
    A = set(allk[0::2]); B = set(allk[1::2])
    print(f"clean val {len(allk)} → half A {len(A)} / half B {len(B)}")

    res = {"global": [], "perclass": []}
    for fit_names, eval_names, tag in ((A, B, "A→B"), (B, A, "B→A")):
        gtf = {k: gt[k] for k in fit_names}
        gte = {k: gt[k] for k in eval_names}
        cfg = {}
        for c in range(7):
            cfg[c] = fit_class(pred, gtf, c)
        ap_g = ap_p = 0.0
        n = 0
        for c in range(7):
            vg = ap50_for_class(pred, gte, c, 0.0005, 0.65)
            conf, iou, sx, sy = cfg[c]
            vp = ap50_for_class(pred, gte, c, conf, iou, sx, sy)
            if vg is None:
                continue
            ap_g += vg; ap_p += vp; n += 1
        ap_g /= n; ap_p /= n
        res["global"].append(ap_g); res["perclass"].append(ap_p)
        print(f"  {tag}: global(.0005/.65) = {ap_g:.4f}   perclass(fit trên nửa kia) = {ap_p:.4f}   Δ={ap_p-ap_g:+.4f}")

    print(f"\nmean global   = {np.mean(res['global']):.4f}")
    print(f"mean perclass = {np.mean(res['perclass']):.4f}")
    print(f"Δ held-out    = {np.mean(res['perclass'])-np.mean(res['global']):+.4f}")


if __name__ == "__main__":
    main()
