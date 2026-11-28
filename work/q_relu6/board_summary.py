# -*- coding: utf-8 -*-
"""Summarize board /run results vs GT and vs host int8 predictions."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

import numpy as np

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
BT = ROOT / "work/q_relu6/board_test"
BO = ROOT / "work/q_relu6/board_out"
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
THR = np.array([0.30, 0.35, 0.45, 0.30, 0.35, 0.30, 0.40])


def cnt_from_dets(dets):
    c = np.zeros(7, int)
    for d in dets:
        k = NAMES.index(d["c"])
        if d["s"] >= THR[k]:
            c[k] += 1
    return c


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    meta = json.loads((BT / "meta.json").read_text(encoding="utf-8"))
    host = np.load(ROOT / "work/q_relu6/real_qatsup_i8_coco.npz")
    tot_tp = tot_fp = tot_fn = 0
    print(f"{'image':22s} {'GT':22s} {'board(tableD)':24s} {'host int8':20s} ans")
    for name in meta:
        j = json.loads((BO / f"{name}.json").read_text(encoding="utf-8"))
        bc = cnt_from_dets(j["dets"])
        gt = meta[name]["gt"]
        gt_str = " ".join(f"{NAMES[k]}{gt[k]}" for k in range(7) if gt[k]) if gt else "(anh nha)"
        b_str = " ".join(f"{NAMES[k]}{int(bc[k])}" for k in range(7) if bc[k]) or "-"
        h_str = "-"
        keys = {k[:-2] for k in host.files if k.endswith("_b")}
        if name in keys:
            s = host[name + "_s"]; c = host[name + "_c"]
            hc = np.zeros(7, int)
            for k in range(7):
                hc[k] = int(((c == k) & (s >= THR[k])).sum())
            h_str = " ".join(f"{NAMES[k]}{int(hc[k])}" for k in range(7) if hc[k]) or "-"
        print(f"{name:22s} {gt_str:22s} {b_str:24s} {h_str:20s} {j.get('answer','')[:40]}")
        if gt is not None:
            g = np.array(gt)
            # box TP/FP/FN vs GT for board dets at table D
            keep = []
            for d in j["dets"]:
                k = NAMES.index(d["c"])
                if d["s"] >= THR[k]:
                    keep.append((k, d["s"], d["b"]))
            counts_gt = g
            used_gt = np.zeros(7, int)
            for k, s, b in sorted(keep, key=lambda t: -t[1]):
                if used_gt[k] < counts_gt[k]:
                    used_gt[k] += 1
                    tot_tp += 1
                else:
                    tot_fp += 1
            tot_fn += int((counts_gt - used_gt).clip(0).sum())
    if tot_tp + tot_fp + tot_fn:
        print(f"\nboard box match (count-level, table D): TP={tot_tp} FP={tot_fp} FN={tot_fn} "
              f"P={tot_tp/max(tot_tp+tot_fp,1):.2f} R={tot_tp/max(tot_tp+tot_fn,1):.2f}")


if __name__ == "__main__":
    main()
