# -*- coding: utf-8 -*-
"""Decode raw-DPL tflite outputs (class probs + 4x16 DFL logits per level) on host."""
import numpy as np

IMG_W, IMG_H, PAD = 320, 240, 8
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def decode_raw_outputs(outs, conf=0.2, iou=0.5, max_det=1000, img_w=IMG_W, img_h=IMG_H, pad=PAD):
    """outs: iterable of arrays (1,h,w,c) with c in {nc, 4*16}. Boxes in pixels 320x240."""
    import detlib
    levels = {}
    for o in outs:
        a = np.asarray(o, dtype=np.float32)
        if a.ndim == 4:
            a = a[0]
        h, w, c = a.shape
        levels.setdefault((h, w), {})["cls" if c == 7 else "dfl"] = a
    allb, alls, allc = [], [], []
    for (h, w), lv in levels.items():
        cls, dfl = lv["cls"], lv["dfl"]
        st = img_h + 2 * pad
        stride = st // h
        assert (img_w // w) == stride, (h, w)
        score = cls.max(-1)
        cls_idx = cls.argmax(-1)
        m = score >= conf
        if not m.any():
            continue
        b = dfl.reshape(h, w, 4, 16)
        b = b - b.max(-1, keepdims=True)
        e = np.exp(b)
        p = e / e.sum(-1, keepdims=True)
        dist = (p * np.arange(16, dtype=np.float32)).sum(-1)  # h,w,4 (l,t,r,b) cells
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        left, top, right, bottom = dist[..., 0], dist[..., 1], dist[..., 2], dist[..., 3]
        cx = (gx + 0.5 + (right - left) * 0.5) * stride
        cy = (gy + 0.5 + (bottom - top) * 0.5) * stride - pad
        bw = (left + right) * stride
        bh = (top + bottom) * stride
        x1 = (cx - bw / 2)[m]; x2 = (cx + bw / 2)[m]
        y1 = (cy - bh / 2)[m]; y2 = (cy + bh / 2)[m]
        bb = np.stack([x1, y1, x2, y2], 1).astype(np.float64)
        bb[:, 0] = np.clip(bb[:, 0], 0, img_w); bb[:, 2] = np.clip(bb[:, 2], 0, img_w)
        bb[:, 1] = np.clip(bb[:, 1], 0, img_h); bb[:, 3] = np.clip(bb[:, 3], 0, img_h)
        ok = (bb[:, 2] > bb[:, 0]) & (bb[:, 3] > bb[:, 1])
        allb.append(bb[ok]); alls.append(score[m][ok].astype(np.float64)); allc.append(cls_idx[m][ok])
    if not allb:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, dtype=int)}
    d = detlib.nms(np.concatenate(allb), np.concatenate(alls), np.concatenate(allc), iou_thr=iou)
    o = np.argsort(-d["scores"])[:max_det]
    return {"boxes": d["boxes"][o], "scores": d["scores"][o], "cls": d["cls"][o]}
