# -*- coding: utf-8 -*-
"""Synthesize realistic desk/phone-camera scenes for domain adaptation."""
import argparse
import random
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
SRC_IM = ROOT / "work/ds_local/images/train"
SRC_LAB = ROOT / "work/ds_local/labels/train"


def grab_crop(img, box):
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x1 = max(0, int((cx - bw / 2) * w) - 6); y1 = max(0, int((cy - bh / 2) * h) - 6)
    x2 = min(w, int((cx + bw / 2) * w) + 6); y2 = min(h, int((cy + bh / 2) * h) + 6)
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
    crop = img[y1:y2, x1:x2].copy(); cm = m[y1:y2, x1:x2].copy()
    ys, xs = np.where(cm > 0)
    if len(xs) < 8:
        return None
    x0, x3 = int(xs.min()), int(xs.max()) + 1
    y0, y3 = int(ys.min()), int(ys.max()) + 1
    crop, cm = crop[y0:y3, x0:x3], cm[y0:y3, x0:x3]
    if cm.mean() < 30:
        cm = np.full(crop.shape[:2], 255, np.uint8)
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
            objs.append((int(c), got[0], got[1]))
        if (i + 1) % 1000 == 0:
            print("extract", i + 1, "/", len(files), "objs=", len(objs), flush=True)
    return objs


def backgrounds():
    bgs = sorted((ROOT / "work/webdata/commons").glob("*/*.jpg"))
    bgs += sorted((ROOT / "work/webdata/ds/images/train").glob("neg_*.jpg"))
    for extra in ("real_case.png", "real_case2.png"):
        p = ROOT / "work/q_relu6" / extra
        if p.exists():
            bgs.append(p)
    return [p for p in bgs if p.exists()]


rng_global = [None]
W_TARGET, H_TARGET = 320, 240


def load_bg(p):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = 420.0 / max(w, h)
    if s < 1:
        im = im.resize((max(4, int(w * s)), max(4, int(h * s))), Image.BILINEAR)
    # random crop then resize to the target frame (object scale varies naturally)
    w, h = im.size
    if s >= 1 and rng_global[0] is not None:
        r = rng_global[0]
        ar = 320.0 / 240.0
        cw = int(round(h * ar)) if w >= h * ar else w
        chh = int(round(cw / ar))
        if cw < w or chh < h:
            x0 = r.randint(0, max(0, w - cw)); y0 = r.randint(0, max(0, h - chh))
            im = im.crop((x0, y0, x0 + cw, y0 + chh))
        out = cv2.resize(np.array(im)[:, :, ::-1], (W_TARGET, H_TARGET), interpolation=cv2.INTER_AREA)
        return out
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def paste_obj(out, obj, alpha, rng):
    oh, ow = out.shape[:2]
    ch, cw = obj.shape[:2]
    x1 = rng.randint(-cw // 3, ow - cw + cw // 3)
    y1 = rng.randint(-ch // 3, oh - ch + ch // 3)
    x2, y2 = x1 + cw, y1 + ch
    sx1, sy1 = max(0, -x1), max(0, -y1)
    sx2, sy2 = cw - max(0, x2 - ow), ch - max(0, y2 - oh)
    if sx2 - sx1 < 8 or sy2 - sy1 < 8:
        return None
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
    a = alpha[sy1:sy2, sx1:sx2][:, :, None]
    o = obj[sy1:sy2, sx1:sx2].astype(np.float32)
    region = out[dy1:dy2, dx1:dx2].astype(np.float32)
    out[dy1:dy2, dx1:dx2] = np.clip(region * (1 - a) + o * a, 0, 255).astype(np.uint8)
    return (dx1, dy1, dx2, dy2)


def degrade(img, rng):
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    k = rng.random()
    if k < 0.35:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.7, 2.0))
    elif k < 0.60:
        s = rng.uniform(0.32, 0.60)
        small = cv2.resize(f, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        f = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    f *= rng.uniform(0.55, 1.35)
    f += rng.uniform(-18, 18)
    f[:, :, 0] *= rng.uniform(0.88, 1.12)
    f[:, :, 2] *= rng.uniform(0.88, 1.12)
    f = np.clip(f, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= rng.uniform(0.6, 1.2)
    hsv[:, :, 2] = (hsv[:, :, 2] - 128) * rng.uniform(0.8, 1.25) + 128
    f = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    f = np.clip(f.astype(np.int16) + np.random.normal(0, rng.uniform(1.5, 8.0), f.shape), 0, 255).astype(np.uint8)
    return f


def make_scene(objs, bgs, rng, W, H):
    rng_global[0] = rng
    W_TARGET, H_TARGET = W, H
    bg = load_bg(rng.choice(bgs))
    if bg.shape[0] != H or bg.shape[1] != W:
        bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA)
    out = bg.copy()
    boxes = []
    n = rng.choices([0, 1, 2, 3], weights=[7, 44, 33, 16])[0]
    for _ in range(n):
        if not objs:
            break
        c, crop, mask = rng.choice(objs)
        if crop.shape[0] < 6 or crop.shape[1] < 6:
            continue
        s = rng.uniform(0.10, 0.46)
        sc = min(W, H) * s / max(crop.shape[:2])
        nw, nh = max(10, int(crop.shape[1] * sc)), max(10, int(crop.shape[0] * sc))
        obj = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        obj = np.clip(obj.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
        rw, rh = nw, nh
        if rng.random() < 0.5:
            M = cv2.getRotationMatrix2D((nw / 2, nh / 2), rng.uniform(-30, 30), 1.0)
            ca, sa = abs(M[0, 0]), abs(M[0, 1])
            rw, rh = int(nh * sa + nw * ca), int(nh * ca + nw * sa)
            M[0, 2] += rw / 2 - nw / 2; M[1, 2] += rh / 2 - nh / 2
            obj = cv2.warpAffine(obj, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            alpha = cv2.warpAffine(alpha, M, (rw, rh), flags=cv2.INTER_LINEAR)
        got = paste_obj(out, obj, alpha, rng)
        if got is None:
            continue
        boxes.append((got, c))
    if rng.random() < 0.5 and boxes:
        j = 0.06
        src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        dst = np.float32([[rng.uniform(0, W * j), rng.uniform(0, H * j)],
                          [W - 1 - rng.uniform(0, W * j), rng.uniform(0, H * j)],
                          [W - 1 - rng.uniform(0, W * j), H - 1 - rng.uniform(0, H * j)],
                          [rng.uniform(0, W * j), H - 1 - rng.uniform(0, H * j)]])
        P = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(out, P, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        nb = []
        for (x1, y1, x2, y2), c in boxes:
            pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
            q = cv2.perspectiveTransform(pts, P).reshape(-1, 2)
            nb.append(((float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())), c))
        boxes = nb
    out = degrade(out, rng)
    labs = []
    for (x1, y1, x2, y2), c in boxes:
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(W), x2), min(float(H), y2)
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        if bw < 0.02 or bh < 0.02 or bw * bh < 0.0015:
            continue
        labs.append("%d %.6f %.6f %.6f %.6f" % (c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, bw, bh))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=240)
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(777)
    objs = extract_objects(a.top or None)
    rng.shuffle(objs)
    nv = max(80, len(objs) // 8)
    tr_objs, va_objs = objs[nv:], objs[:nv]
    bgs = backgrounds()
    rng.shuffle(bgs)
    nbv = max(10, len(bgs) // 8)
    tr_bgs, va_bgs = bgs[nbv:], bgs[:nbv]
    print("objects", len(tr_objs), len(va_objs), "bgs", len(tr_bgs), len(va_bgs), flush=True)
    outroot = ROOT / "work/synth2" / ("%dx%d" % (a.w, a.h))
    for sp, n, ob, bgp in (("train", a.train, tr_objs, tr_bgs), ("val", a.val, va_objs, va_bgs)):
        (outroot / "images" / sp).mkdir(parents=True, exist_ok=True)
        (outroot / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im, labs = make_scene(ob, bgp, rng, a.w, a.h)
            Image.fromarray(im).save(outroot / "images" / sp / ("s2_%06d.jpg" % i), quality=rng.randint(45, 88))
            (outroot / "labels" / sp / ("s2_%06d.txt" % i)).write_text("\n".join(labs) + ("\n" if labs else ""))
            if (i + 1) % 1000 == 0:
                print(sp, i + 1, flush=True)
    print("done", outroot, flush=True)


if __name__ == "__main__":
    main()