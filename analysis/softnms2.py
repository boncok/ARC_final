# -*- coding: utf-8 -*-
"""Soft-NMS đúng (per-class, giữ chỉ số gốc) trên cache raw predictions của q_kd2."""
import importlib.util, sys
from pathlib import Path
import numpy as np

SOL = Path(__file__).resolve().parents[1] / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "lib"))

spec = importlib.util.spec_from_file_location("eval_q", SOL / "scripts/04_eval_q.py")
eval_q = importlib.util.module_from_spec(spec); spec.loader.exec_module(eval_q)

CACHE = Path(r"F:\tele\edge-ai-challenge-2026-lan-2\qual_work\predcache_val_kd2.npz")


def _iou(b1, rest):
    xx1 = np.maximum(b1[0], rest[:, 0]); yy1 = np.maximum(b1[1], rest[:, 1])
    xx2 = np.minimum(b1[2], rest[:, 2]); yy2 = np.minimum(b1[3], rest[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1])
    return inter / np.maximum(1e-9, a1 + a2 - inter)


def soft_nms(b, s, c, sigma=0.5, method="gaussian", min_score=0.0005, max_out=100):
    """b:(N,4) s:(N,) c:(N,) → dict. Decay score theo IoU với box đã chọn, giữ chỉ số gốc."""
    out_b, out_s, out_c = [], [], []
    for cl in np.unique(c):
        m = c == cl
        bb = b[m].astype(np.float64).copy()
        ss = s[m].astype(np.float64).copy()
        orig = np.arange(len(ss))
        chosen_idx = []
        while orig.size > 0:
            j = int(np.argmax(ss))
            chosen_idx.append(orig[j])
            if orig.size == 1:
                break
            rest = np.delete(np.arange(orig.size), j)
            ov = _iou(bb[j], bb[rest])
            if method == "gaussian":
                ss[rest] = ss[rest] * np.exp(-(ov ** 2) / max(sigma, 1e-6))
            else:
                ss[rest] = np.where(ov > 0.65, ss[rest] * (1.0 - ov), ss[rest])
            keep = np.ones(orig.size, dtype=bool)
            keep[j] = False
            keep[rest[ss[rest] < min_score]] = False
            bb, ss, orig = bb[keep], ss[keep], orig[keep]
        sel = np.array(chosen_idx, dtype=int)
        out_b.append(b[m][sel]); out_s.append(s[m][sel]); out_c.append(np.full(len(sel), cl))
    if not out_b:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, dtype=int)}
    bb = np.concatenate(out_b); ss = np.concatenate(out_s); cc = np.concatenate(out_c)
    if len(ss) > max_out:
        o = np.argsort(-ss)[:max_out]
        bb, ss, cc = bb[o], ss[o], cc[o]
    return {"boxes": bb, "scores": ss, "cls": cc}


def main():
    import detlib
    z = np.load(CACHE, allow_pickle=True)
    names = list(z["names"])
    pred = {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    gt = eval_q.load_gt(SOL / "dataset/images/val", SOL / "dataset/labels/val")
    keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}
    pred = {k: v for k, v in pred.items() if k in gt}
    print(f"clean val {len(gt)} imgs / {sum(len(g['boxes']) for g in gt.values())} boxes")

    def hard(d):
        b, s, c = d["boxes"], d["scores"], d["cls"]
        if not len(s):
            return d
        m = s >= 0.0005
        r = detlib.nms(b[m], s[m], c[m], iou_thr=0.65)
        if len(r["scores"]) > 100:
            o = np.argsort(-r["scores"])[:100]
            r = {"boxes": r["boxes"][o], "scores": r["scores"][o], "cls": r["cls"][o]}
        return r

    for iou in (0.5, 0.6, 0.65, 0.7):
        out = {}
        for k, d in pred.items():
            m = d["scores"] >= 0.0005
            r = detlib.nms(d["boxes"][m], d["scores"][m], d["cls"][m], iou_thr=iou)
            if len(r["scores"]) > 100:
                o = np.argsort(-r["scores"])[:100]
                r = {"boxes": r["boxes"][o], "scores": r["scores"][o], "cls": r["cls"][o]}
            out[k] = r
        eval_q.evaluate(out, gt, f"hard NMS iou={iou}")
    for sigma in (0.3, 0.5, 0.7, 1.0):
        out = {k: soft_nms(d["boxes"][d["scores"] >= 0.0005], d["scores"][d["scores"] >= 0.0005],
                           d["cls"][d["scores"] >= 0.0005], sigma=sigma) for k, d in pred.items()}
        eval_q.evaluate(out, gt, f"soft gauss sigma={sigma}")


if __name__ == "__main__":
    main()
