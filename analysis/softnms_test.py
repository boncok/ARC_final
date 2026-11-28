# -*- coding: utf-8 -*-
"""Thu soft-NMS (linear + gaussian) trên cache raw predictions của q_kd2."""
import importlib.util, sys
from pathlib import Path
import numpy as np

SOL = Path(__file__).resolve().parents[1] / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "lib"))
import detlib

spec = importlib.util.spec_from_file_location("eval_q", SOL / "scripts/04_eval_q.py")
eval_q = importlib.util.module_from_spec(spec); spec.loader.exec_module(eval_q)

CACHE = Path(r"F:\tele\edge-ai-challenge-2026-lan-2\qual_work\predcache_val_kd2.npz")


def iou_matrix(b, s, c):
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(-s)
    keep, decayed = [], s.copy()
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1: break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
        inter = w * h
        ov = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
        same = c[rest] == c[i]
        ov = np.where(same, ov, 0.0)
        order = rest
    return keep


def soft_nms(b, s, c, sigma=0.5, thresh=0.001, method="gaussian", iou_cap=0.9):
    """Soft-NMS đơn giản, áp riêng theo lớp."""
    out_b, out_s, out_c = [], [], []
    for cl in np.unique(c):
        m = c == cl
        bb, ss = b[m].astype(np.float64), s[m].astype(np.float64)
        idx = np.arange(len(ss))
        order = np.argsort(-ss)
        bb, ss, idx = bb[order], ss[order], idx[order]
        keep = []
        while order.size > 0 or len(bb) > 0:
            if len(bb) == 0: break
            i = 0
            keep.append(i)
            if len(bb) == 1: break
            xx1 = np.maximum(bb[i, 0], bb[1:, 0]); yy1 = np.maximum(bb[i, 1], bb[1:, 1])
            xx2 = np.minimum(bb[i, 2], bb[1:, 2]); yy2 = np.minimum(bb[i, 3], bb[1:, 3])
            w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
            inter = w * h
            a1 = (bb[i, 2] - bb[i, 0]) * (bb[i, 3] - bb[i, 1])
            a2 = (bb[1:, 2] - bb[1:, 0]) * (bb[1:, 3] - bb[1:, 1])
            ov = inter / np.maximum(1e-9, a1 + a2 - inter)
            if method == "gaussian":
                ss[1:] = ss[1:] * np.exp(-(ov ** 2) / sigma)
            else:
                ss[1:] = np.where(ov > iou_cap, ss[1:] * (1 - ov), ss[1:])
            bb, ss = bb[1:], ss[1:]
        sel = np.array(keep, dtype=int)
        keepb = b[m][order][sel]
        keeps = s[m][order][sel]
        out_b.append(keepb); out_s.append(keeps); out_c.append(np.full(len(sel), cl))
    if not out_b:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, dtype=int)}
    return {"boxes": np.concatenate(out_b), "scores": np.concatenate(out_s), "cls": np.concatenate(out_c)}


def main():
    z = np.load(CACHE, allow_pickle=True)
    names = list(z["names"])
    pred = {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    gt = eval_q.load_gt(SOL / "dataset/images/val", SOL / "dataset/labels/val")
    keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}
    pred = {k: v for k, v in pred.items() if k in gt}
    print(f"clean val {len(gt)} imgs / {sum(len(g['boxes']) for g in gt.values())} boxes")

    def run(fn, label):
        out = {k: fn(v) for k, v in pred.items()}
        eval_q.evaluate(out, gt, label)

    def hard(d):
        b, s, c = d["boxes"], d["scores"], d["cls"]
        if not len(s): return d
        m = s >= 0.0005
        r = detlib.nms(b[m], s[m], c[m], iou_thr=0.65)
        if len(r["scores"]) > 100:
            o = np.argsort(-r["scores"])[:100]
            r = {"boxes": r["boxes"][o], "scores": r["scores"][o], "cls": r["cls"][o]}
        return r

    run(hard, "hard NMS 0.65 (baseline)")
    for sigma in (0.3, 0.5, 0.7):
        run(lambda d, s=sigma: (lambda r: r if len(r["scores"]) <= 100 else {k: v[np.argsort(-r["scores"])[:100]] for k, v in r.items()})(
            soft_nms(d["boxes"][d["scores"] >= 0.0005], d["scores"][d["scores"] >= 0.0005], d["cls"][d["scores"] >= 0.0005], sigma=s)),
            f"soft gaussian sigma={sigma}")


if __name__ == "__main__":
    main()
