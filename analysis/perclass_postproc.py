# -*- coding: utf-8 -*-
"""Tối ưu hậu xử lý THEO TỪNG LỚP cho model 197k.

AP50 của mỗi lớp chỉ phụ thuộc vào detection của chính lớp đó ⇒ tối ưu
(conf_thr, nms_iou, scale biên) riêng từng lớp là bài toán tách rời.
Quét trên cache raw predictions của val sạch, lưu cấu hình tốt nhất ra JSON.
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


def class_ap50(dets, gt, c):
    """dets: list (score, box) cho lớp c. gt: {name: {...}}."""
    npos = sum(int((g["cls"] == c).sum()) for g in gt.values())
    if npos == 0:
        return None
    if not dets:
        return 0.0
    dets = sorted(dets, key=lambda t: -t[0])
    used = {n: np.zeros(len(g["boxes"]), bool) for n, g in gt.items()}
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for i, (s, b) in enumerate(dets):
        name = b[4]
        box = b[:4]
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


def main():
    gt = eq.load_gt(DS / "images/val", DS / "labels/val")
    keep = {l.strip() for l in (Q / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}

    z = np.load(CACHE, allow_pickle=True)
    names = [str(n) for n in z["names"]]
    pred = {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    pred = {k: v for k, v in pred.items() if k in gt}

    best = {}
    total = 0.0
    print(f"{'class':10s} {'AP50 base':>9s} {'best':>7s} {'conf':>8s} {'iou':>5s} {'sx':>5s} {'sy':>5s} {'nbox':>6s}")
    for c in range(7):
        # gom detection của lớp c, áp scale biên (x,y) quanh tâm box
        entries = []
        for name, d in pred.items():
            m = d["cls"] == c
            for b, s in zip(d["boxes"][m], d["scores"][m]):
                entries.append((float(s), b, name))
        gt_c = sum(int((g["cls"] == c).sum()) for g in gt.values())

        def eval_cfg(conf, iou, sx, sy):
            kept = []
            # NMS trên toàn bộ ảnh của lớp này
            for name, d in pred.items():
                m = d["cls"] == c
                b = d["boxes"][m]
                s = d["scores"][m]
                m2 = s >= conf
                if not m2.any():
                    continue
                r = detlib.nms(b[m2], s[m2], np.full(int(m2.sum()), c), iou_thr=iou)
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
                    kept.append((float(s2), np.array([b2[0], b2[1], b2[2], b2[3], 0]), name))
            # cần gán name: dựng lại tuple có name
            return kept

        # phiên bản gọn: tự NMS rồi tính AP
        def ap_for(conf, iou, sx, sy):
            dets = []
            for name, d in pred.items():
                m = d["cls"] == c
                b = d["boxes"][m]
                s = d["scores"][m]
                m2 = s >= conf
                if not m2.any():
                    continue
                r = detlib.nms(b[m2], s[m2], np.full(int(m2.sum()), c), iou_thr=iou)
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
                    dets.append((float(s2), np.array([b2[0], b2[1], b2[2], b2[3], 0]), name))
            # AP với name tách riêng
            dets = [(s, (bb, nm)) for s, bb, nm in dets]
            return _ap(dets, gt, c)

        base = ap_for(0.001, 0.65, 1.0, 1.0)
        bestcfg = (base, 0.001, 0.65, 1.0, 1.0)
        for conf in (0.0005, 0.001, 0.003, 0.01, 0.03):
            for iou in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
                v = ap_for(conf, iou, 1.0, 1.0)
                if v > bestcfg[0]:
                    bestcfg = (v, conf, iou, 1.0, 1.0)
        # tinh chỉnh biên
        v0, cf0, iu0 = bestcfg[0], bestcfg[1], bestcfg[2]
        for sx in (0.94, 0.97, 1.0, 1.03, 1.06):
            for sy in (0.94, 0.97, 1.0, 1.03, 1.06):
                if sx == 1.0 and sy == 1.0:
                    continue
                v = ap_for(cf0, iu0, sx, sy)
                if v > bestcfg[0]:
                    bestcfg = (v, cf0, iu0, sx, sy)
        nbox = sum(1 for name, d in pred.items() for s in d["scores"][d["cls"] == c] if s >= bestcfg[1])
        print(f"{eq.CLASSES[c]:10s} {base:9.4f} {bestcfg[0]:7.4f} {bestcfg[1]:8.4f} "
              f"{bestcfg[2]:5.2f} {bestcfg[3]:5.2f} {bestcfg[4]:5.2f} {nbox:6d}")
        best[str(c)] = {"conf": bestcfg[1], "iou": bestcfg[2], "sx": bestcfg[3], "sy": bestcfg[4],
                        "ap50": bestcfg[0]}
        total += bestcfg[0]

    print(f"\nMEAN best AP50 = {total/7:.4f}  (base 0.9270 với conf .001 / iou .65)")
    out = ROOT / "qual_work/best_postproc_kd2.json"
    out.write_text(json.dumps(best, indent=2))
    print("saved", out)


def _ap(dets, gt, c):
    npos = sum(int((g["cls"] == c).sum()) for g in gt.values())
    if npos == 0:
        return 0.0
    if not dets:
        return 0.0
    dets = sorted(dets, key=lambda t: -t[0])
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


if __name__ == "__main__":
    main()
