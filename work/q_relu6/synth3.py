import sys, random
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6")
from pathlib import Path
from PIL import Image
import numpy as np, cv2
import synth2

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
OUT = ROOT / "work/synth3/320x240"
rg = random.Random(2026)


def grab(p, b, pad=0.0):
    im = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = im.shape[:2]
    cx, cy, bw, bh = b
    x1 = int(max(0, (cx - bw / 2 - pad) * w)); x2 = int(min(w, (cx + bw / 2 + pad) * w))
    y1 = int(max(0, (cy - bh / 2 - pad) * h)); y2 = int(min(h, (cy + bh / 2 + pad) * h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = im[y1:y2, x1:x2]
    mask = np.full(crop.shape[:2], 255, np.uint8)
    return crop, mask


def objects_from(src_im, src_lab, every=3):
    objs = []
    files = sorted(src_im.glob("*.png"))
    for i, p in enumerate(files):
        if i % every:
            continue
        lp = src_lab / (p.stem + ".txt")
        if not lp.exists():
            continue
        for l in lp.read_text().splitlines():
            if not l.strip():
                continue
            c, *b = l.split()
            got = grab(src_im.parents[1] / "labels/blank.png" if False else p, list(map(float, b)))
            if got:
                objs.append((int(c), got[0], got[1]))
    return objs


def bg_from_local(src_im, src_lab, every=3):
    """Background = in-domain scene with an EXACT mask over every annotated object."""
    bgs = []
    files = sorted(src_im.glob("*.png"))
    for i, p in enumerate(files):
        if i % every:
            continue
        lp = src_lab / (p.stem + ".txt")
        im = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = im.shape[:2]
        m = np.zeros((h, w), np.uint8)
        if not lp.exists() or not lp.read_text().strip():
            continue  # background must have had objects (full scene, no black bands)
        if lp.exists():
            for l in lp.read_text().splitlines():
                if not l.strip():
                    continue
                c, cx, cy, bw, bh = map(float, l.split())
                x1 = int(max(0, (cx - bw / 2) * w)) - 3; x2 = int(min(w, (cx + bw / 2) * w)) + 3
                y1 = int(max(0, (cy - bh / 2) * h)) - 3; y2 = int(min(h, (cy + bh / 2) * h)) + 3
                m[y1:y2, x1:x2] = 255
        if m.any():
            im = cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
        bgs.append(im)
    return bgs


def scene3(objs, bgs, rng, W=320, H=240):
    bg = bgs[rng.randrange(len(bgs))].copy()
    if bg.shape[0] != H or bg.shape[1] != W:
        bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA)
    out = synth2.degrade(bg, rng)
    boxes = []
    n = rng.choices([0, 1, 2, 3, 4], weights=[6, 34, 30, 20, 10])[0]
    for _ in range(n):
        if not objs:
            break
        c, crop, mask = objs[rng.randrange(len(objs))]
        if crop.shape[0] < 6 or crop.shape[1] < 6:
            continue
        s = rng.uniform(0.12, 0.55)
        sc = min(W, H) * s / max(crop.shape[:2])
        nw, nh = max(10, int(crop.shape[1] * sc)), max(10, int(crop.shape[0] * sc))
        obj = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        obj = np.clip(obj.astype(np.float32) * rng.uniform(0.88, 1.10) + rng.uniform(-10, 10), 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            M = cv2.getRotationMatrix2D((nw / 2, nh / 2), rng.uniform(-25, 25), 1.0)
            ca, sa = abs(M[0, 0]), abs(M[0, 1])
            rw, rh = int(nh * sa + nw * ca), int(nh * ca + nw * sa)
            M[0, 2] += rw / 2 - nw / 2; M[1, 2] += rh / 2 - nh / 2
            obj = cv2.warpAffine(obj, M, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            alpha = cv2.warpAffine(alpha, M, (rw, rh), flags=cv2.INTER_LINEAR)
        got = synth2.paste_obj(out, obj, alpha, rng)
        if got is None:
            continue
        boxes.append((got, c))
    if boxes and rng.random() < 0.35:
        j = 0.04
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
    labs = []
    for (x1, y1, x2, y2), c in boxes:
        x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        if bw < 0.02 or bh < 0.02 or bw * bh < 0.0015:
            continue
        labs.append("%d %.6f %.6f %.6f %.6f" % (c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, bw, bh))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), labs


SRC = ROOT / "work/ds_local"
objs = objects_from(SRC / "images/train", SRC / "labels/train", every=2)
print("objects", len(objs), flush=True)
bgs = bg_from_local(SRC / "images/train", SRC / "labels/train", every=3)
print("bgs", len(bgs), flush=True)
rg.shuffle(objs); rg.shuffle(bgs)
nv = max(40, len(bgs) // 10)
for sp, n, bs in (("train", 4000, bgs[nv:]), ("val", 400, bgs[:nv])):
    (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im, labs = scene3(objs, bs, rg)
        Image.fromarray(im).save(OUT / "images" / sp / ("s3_%06d.jpg" % i), quality=rg.randint(55, 92))
        (OUT / "labels" / sp / ("s3_%06d.txt" % i)).write_text("\n".join(labs) + ("\n" if labs else ""))
        if (i + 1) % 1000 == 0:
            print(sp, i + 1, flush=True)
print("done", OUT, flush=True)
