# -*- coding: utf-8 -*-
"""Shared helpers: val list, preprocessing, decoding of the 3 export-head levels, NMS."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Du lieu da duoc di chuyen; uu tien layout moi, fallback layout cu neu con.
QUAL = Path(os.environ.get("LAN2_DATA") or r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers")
SOL = QUAL / "QUALIFIER_SOLUTION"
if not (SOL / "scripts" / "04_eval_q.py").exists():
    SOL = ROOT / "solution"
VAL_CLEAN = SOL / "data" / "val_clean.txt"
IMG_DIR = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/images/val")
LAB_DIR = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/labels/val")
if not IMG_DIR.exists():
    IMG_DIR = QUAL / "train" / "images"
    LAB_DIR = QUAL / "train" / "labels"

IMG_W, IMG_H = 320, 240
CONF_THR, NMS_IOU, MAX_DET = 0.0005, 0.65, 100


def eval_names(limit=120):
    keep = sorted(l.strip() for l in VAL_CLEAN.read_text().splitlines() if l.strip())
    return keep[:limit] if limit and limit > 0 else keep


def load_image(name):
    """RGB float32 HWC in [0,1] at native 320x240 (letterbox pad is baked in the graph)."""
    im = Image.open(IMG_DIR / name).convert("RGB")
    if im.size != (IMG_W, IMG_H):
        im = im.resize((IMG_W, IMG_H), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_eval_module():
    """Import the official metric implementation (04_eval_q.py) and its detlib."""
    os.environ.setdefault("LAN2_DATA", str(QUAL))
    for p in (str(SOL / "lib"), str(SOL / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["evalq"] = m
    spec.loader.exec_module(m)
    return m


def load_gt(names=None):
    m = load_eval_module()
    gt = m.load_gt(IMG_DIR, LAB_DIR)
    if names is not None:
        gt = {k: v for k, v in gt.items() if k in set(names)}
    return gt, m


def _nms(boxes, scores, cls, iou_thr):
    import detlib
    return detlib.nms(boxes, scores, cls, iou_thr=iou_thr)


def decode_outputs(outs, conf=CONF_THR, iou=NMS_IOU, max_det=MAX_DET):
    """outs: list of level tensors [H,W,12] = p_obj, cx, cy, w, h, cls probs (already probabilities).

    p_obj is max_c sigmoid(cls_c) (ultralytics score), so score == p_obj, class == argmax(cls).
    """
    allb, alls, allc = [], [], []
    for o in outs:
        o = np.asarray(o, dtype=np.float32)
        score = o[..., 0]
        cls = o[..., 5:].argmax(-1)
        m = score >= conf
        if not m.any():
            continue
        cx, cy, w, h = o[..., 1][m], o[..., 2][m], o[..., 3][m], o[..., 4][m]
        b = np.stack([(cx - w / 2) * IMG_W, (cy - h / 2) * IMG_H,
                      (cx + w / 2) * IMG_W, (cy + h / 2) * IMG_H], 1).astype(np.float64)
        b[:, 0] = np.clip(b[:, 0], 0, IMG_W); b[:, 2] = np.clip(b[:, 2], 0, IMG_W)
        b[:, 1] = np.clip(b[:, 1], 0, IMG_H); b[:, 3] = np.clip(b[:, 3], 0, IMG_H)
        ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        allb.append(b[ok]); alls.append(score[m][ok].astype(np.float64)); allc.append(cls[m][ok])
    if not allb:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, dtype=int)}
    b = np.concatenate(allb); s = np.concatenate(alls); c = np.concatenate(allc)
    d = _nms(b, s, c, iou)
    o = np.argsort(-d["scores"])[:max_det]
    return {"boxes": d["boxes"][o], "scores": d["scores"][o], "cls": d["cls"][o]}


def save_preds(path, preds):
    d = {}
    for k, v in preds.items():
        d[k + "_b"] = np.asarray(v["boxes"], dtype=np.float64)
        d[k + "_s"] = np.asarray(v["scores"], dtype=np.float64)
        d[k + "_c"] = np.asarray(v["cls"], dtype=np.int64)
    np.savez(path, **d)


def load_preds(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.endswith("_b"):
            n = k[:-2]
            out[n] = {"boxes": z[n + "_b"], "scores": z[n + "_s"], "cls": z[n + "_c"]}
    return out
