# -*- coding: utf-8 -*-
"""Copy-paste augmentation: source objects (ds_local) on real backgrounds.

Extracts one random labelled object per source image with GrabCut, then pastes
1-4 objects at random scale/rotation/position/lighting onto COCO/Commons real
backgrounds. Output is YOLO-format detection data at the requested resolution.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
SRC_IM = ROOT / "work/ds_local/images/train"
SRC_LAB = ROOT / "work/ds_local/labels/train"
OUT = ROOT / "work/synth"


def grab_crop(img, box):
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x1 = max(0, int((cx - bw / 2) * w) - 5); y1 = max(0, int((cy - bh / 2) * h) - 5)
    x2 = min(w, int((cx + bw / 2) * w) + 5); y2 = min(h, int((cy + bh / 2) * h) + 5)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[y1:y2, x1:x2] = cv2.GC_PR_FGD
    ix1, ix2 = x1 + (x2 - x1) // 5, x2 - (x2 - x1) // 5
    iy1, iy2 = y1 + (y2 - y1) // 5, y2 - (y2 - y1) // 5
    mask[iy1:iy2, ix1:ix2] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, mask, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    area = int((m[y1:y2, x1:x2] > 0).sum())
    ba = (x2 - x1) * (y2 - y1)
    if area < max(20, int(0.12 * ba)):
        m = np.zeros((h, w), np.uint8)
        cv2.rectangle(m, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), 255, -1)
    crop = img[y1:y2, x1:x2].copy()
    cm = m[y1:y2, x1:x2].copy()
    ys, xs = np.where(cm > 0)
    if len(xs) < 8:
        return None
    x0, x3 = int(xs.min()), int(xs.max()) + 1
    y0, y3 = int(ys.min()), int(ys.max()) + 1
    crop, cm = crop[y0:y3, x0:x3], cm[y0:y3, x0:x3]
    return crop, cm


def extract_objects(limit=None):
    rng = random.Random(123)
    files = sorted(SRC_IM.glob("*.png"))
    rng.shuffle(files)
    if limit:
        files = files[:limit]
    objs = []
    for i, p in enumerate(files):
        lines = (SRC_LAB / (p.stem + ".txt")).read_text().splitlines()
        boxes = [list(map(float, l.split())) for l in lines if l.strip()]
        if not boxes:
            continue
        c, *b = rng.choice(boxes)
        im = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
        got = grab_crop(im, b)
        if got:
            objs.append((int(c), got[0], got[1], p.stem))
        if (i + 1) % 1000 == 0:
            print(f"extract {i+1}/{len(files)} objs={len(objs)}", flush=True)
    return objs


def backgrounds():
    bgs = sorted((ROOT / "work/webdata/ds/images/train").glob("neg_*.jpg"))
    bgs += sorted((ROOT / "work/webdata/commons").glob("*/*.jpg"))
    bgs += [ROOT / "work/q_relu6/real_case.png", ROOT / "work/q_relu6/real_case2.png"]
    return [p for p in bgs if p.exists()]


def make_scene(objs, bgs, rng, W, H, natural=False):
    bg = np.array(Image.open(rng.choice(bgs)).convert("RGB").resize((W, H), Image.BILINEAR))
    bg = cv2.cvtColor(bg, cv2.COLOR_RGB2BGR)
    out = bg.copy()
    labels = []
    placed = []
    n = rng.choices([1, 2, 3, 4], weights=[45, 30, 18, 7])[0]
    for _ in range(n):
        c, crop, mask, stem = rng.choice(objs)
        if crop.shape[0] < 6 or crop.shape[1] < 6:
            continue
        # scale: max side 18-58% of frame, preserve aspect
        r = rng.uniform(0.18, 0.58)
        target = min(W, H) * r
        sc = target / max(crop.shape[:2])
        if sc <= 0:
            continue
        nw, nh = max(8, int(crop.shape[1] * sc)), max(8, int(crop.shape[0] * sc))
        if nw > W * 0.65 or nh > H * 0.72:
            continue
        obj = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        # light/color jitter
        alpha_col = alpha[:, :, None]
        gain = rng.uniform(0.82, 1.18)
        bias = rng.uniform(-10, 10)
        obj = np.clip(obj.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        angle = rng.uniform(-28, 28)
        M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
        ca, sa = abs(M[0, 0]), abs(M[0, 1])
        rw, rh = int(nh * sa + nw * ca), int(nh * ca + nw * sa)
        M[0, 2] += rw / 2 - nw / 2; M[1, 2] += rh / 2 - nh / 2
        obj = cv2.warpAffine(obj, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        alpha = cv2.warpAffine(alpha, M, (rw, rh), flags=cv2.INTER_LINEAR)
        if natural:
            srcp = np.float32([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]])
            jx, jy = rw * 0.10, rh * 0.10
            dstp = np.float32([[rng.uniform(0, jx), rng.uniform(0, jy)],
                               [rw - 1 + rng.uniform(-jx, 0), rng.uniform(0, jy)],
                               [rw - 1 + rng.uniform(-jx, 0), rh - 1 + rng.uniform(-jy, 0)],
                               [rng.uniform(0, jx), rh - 1 + rng.uniform(-jy, 0)]])
            pm = cv2.getPerspectiveTransform(srcp, dstp)
            x0, y0 = np.floor(dstp.min(0)).astype(int); x1, y1 = np.ceil(dstp.max(0)).astype(int) + 1
            pm[0, 2] -= x0; pm[1, 2] -= y0
            obj = cv2.warpPerspective(obj, pm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            alpha = cv2.warpPerspective(alpha, pm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
            rw, rh = x1 - x0, y1 - y0
            sig = rng.uniform(0.2, 1.1)
            if sig > 0.3:
                obj = cv2.GaussianBlur(obj, (0, 0), sig)
                alpha = cv2.GaussianBlur(alpha, (0, 0), sig * 0.6)
        if rw >= W or rh >= H:
            continue
        x = rng.randint(0, W - rw); y = rng.randint(0, H - rh)
        # reject heavy overlap with previous objects
        box = (x, y, x + rw, y + rh)
        if any(min(box[2], q[2]) - max(box[0], q[0]) > 0 and
               min(box[3], q[3]) - max(box[1], q[1]) > 0 for q in placed):
            continue
        placed.append(box)
        if natural and rng.random() < 0.25:
            band = rng.randint(2, max(3, rh // 5))
            py = rng.randint(0, max(0, rh - band))
            obj[py:py + band] = bg[y + py:y + py + band, x:x + rw]
        a = np.clip(alpha, 0, 1)[:, :, None]
        roi = out[y:y + rh, x:x + rw]
        out[y:y + rh, x:x + rw] = (roi * (1 - a) + obj * a).astype(np.uint8)
        # soft shadow
        sh = np.zeros((H, W), np.uint8)
        cv2.ellipse(sh, (x + rw // 2, y + rh + 2), (rw // 2, max(3, rh // 18)), 0, 0, 360, 90, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 3).astype(np.float32) / 255.0 * 0.18
        out = (out * (1 - sh[:, :, None])).astype(np.uint8)
        cx, cy = (x + rw / 2) / W, (y + rh / 2) / H
        bw, bh = rw / W, rh / H
        labels.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=240)
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--natural", action="store_true")
    a = ap.parse_args()
    rng = random.Random(456)
    objs = extract_objects()
    rng.shuffle(objs)
    nv = max(100, len(objs) // 8)
    tr_objs, va_objs = objs[nv:], objs[:nv]
    bgs = backgrounds()
    rng.shuffle(bgs)
    nbv = max(10, len(bgs) // 8)
    tr_bgs, va_bgs = bgs[nbv:], bgs[:nbv]
    print(f"objects train={len(tr_objs)} val={len(va_objs)}; bgs train={len(tr_bgs)} val={len(va_bgs)}")
    prefix = "synth_nat_" if a.natural else ""
    outroot = OUT / f"{prefix}{a.w}x{a.h}"
    for sp, n, ob, bgp in (("train", a.train, tr_objs, tr_bgs), ("val", a.val, va_objs, va_bgs)):
        (outroot / "images" / sp).mkdir(parents=True, exist_ok=True)
        (outroot / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im, labs = make_scene(ob, bgp, rng, a.w, a.h, a.natural)
            Image.fromarray(im).save(outroot / "images" / sp / f"syn_{i:06d}.jpg", quality=rng.randint(70, 95) if a.natural else 94)
            (outroot / "labels" / sp / f"syn_{i:06d}.txt").write_text("\n".join(labs) + ("\n" if labs else ""))
            if (i + 1) % 1000 == 0:
                print(sp, i + 1, flush=True)
    print("done", outroot)


if __name__ == "__main__":
    main()
