# -*- coding: utf-8 -*-
"""Compare an int8 detector against its FP32 twin on N arbitrary test images.

Reference = FP32 detections after the firmware dedup, conf floor 0.20.
Metrics:
  * per-class count agreement at the firmware ANSWER_THR_CLASS table
  * box match same-class IoU>=0.5: int8 recall of FP32 boxes, precision
  * geometric matches with different class (confusion)
  * score drop for matched pairs
  * FP32 boxes >=0.45 recovered by int8 at >=0.45 (display-relevant recall)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402
from count_eval import NAMES, dedup  # noqa: E402

THR = np.array([0.30, 0.30, 0.30, 0.30, 0.50, 0.30, 0.45])
IMGDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/test/images")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_it(path):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    return it, ind, outd


def run(it_path, names):
    it, ind, outd = load_it(it_path)
    res = {}
    q = ind["dtype"] in (np.int8, np.int16)
    for n in names:
        p = IMGDIR / f"{n}.png"
        from PIL import Image
        im = Image.open(p).convert("RGB")
        if im.size != (320, 240):
            im = im.resize((320, 240), Image.BILINEAR)
        img = np.asarray(im, dtype=np.float32) / 255.0
        if q:
            s, z = ind["quantization"]
            if ind["dtype"] == np.int8:
                x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None]
            else:
                x = np.clip(np.round(img / s + z), -32768, 32767).astype(np.int16)[None]
        else:
            x = img[None].astype(np.float32)
        it.set_tensor(ind["index"], x)
        it.invoke()
        outs = []
        for o in outd:
            y = it.get_tensor(o["index"])
            qs, qz = o["quantization"]
            if o["dtype"] in (np.int8, np.int16):
                f = (y.astype(np.float32) - qz) * qs
            else:
                f = y.astype(np.float32)
            outs.append(f.reshape(o["shape"][1:]))
        if len(outd) == 6:
            from raw_decode import decode_raw_outputs
            d = decode_raw_outputs(outs, conf=0.20, iou=0.50)
            b, sc, cl = dedup(d, 0.50)
        else:
            d = C.decode_outputs(outs, conf=0.20, iou=0.50, max_det=1000)
            b, sc, cl = dedup(d, 0.50)
        o = np.argsort(-sc)
        res[n] = (b[o], sc[o], cl[o])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", required=True)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    C.load_eval_module()
    names = sorted(p.stem for p in IMGDIR.glob("*.png"))
    rng = np.random.default_rng(a.seed)
    names = [names[i] for i in rng.choice(len(names), size=min(a.n, len(names)), replace=False)]

    ri = run(a.int8, names)
    rf = run(a.fp32, names)

    n = len(names)
    cnt_exact = 0
    cnt_abs = 0
    tp = fp_n = 0
    conf = 0
    drops = []
    ious = []
    rec45 = tot45 = 0
    per_rec = np.zeros(7)
    per_tot = np.zeros(7)
    agg_i = np.zeros(7)
    agg_f = np.zeros(7)
    img_diff = 0
    for nm in names:
        bi, si, ci = ri[nm]
        bf, sf, cf = rf[nm]
        diff = 0
        for k in range(7):
            ni = int(((ci == k) & (si >= THR[k])).sum())
            nf = int(((cf == k) & (sf >= THR[k])).sum())
            cnt_exact += int(ni == nf)
            cnt_abs += abs(ni - nf)
            agg_i[k] += ni
            agg_f[k] += nf
            diff += abs(ni - nf)
        img_diff += int(diff > 0)
        used = np.zeros(len(bf), bool)
        for i in range(len(bi)):
            best, bj = 0.5, -1
            for j in range(len(bf)):
                if used[j]:
                    continue
                v = iou(bi[i], bf[j])
                if v > best:
                    best, bj = v, j
            if bj >= 0:
                used[bj] = True
                if ci[i] == cf[bj]:
                    tp += 1
                    drops.append(float(sf[bj] - si[i]))
                    ious.append(best)
                else:
                    conf += 1
        fp_n += len(bi)
        for j in range(len(bf)):
            if sf[j] >= 0.45:
                tot45 += 1
                hit = any(iou(bi[i], bf[j]) >= 0.5 and ci[i] == cf[j] and si[i] >= 0.45
                          for i in range(len(bi)))
                rec45 += int(hit)
            per_tot[cf[j]] += 1
            if any(iou(bi[i], bf[j]) >= 0.5 and ci[i] == cf[j] for i in range(len(bi))):
                per_rec[cf[j]] += 1

    print(f"images={n} | FP32 boxes={fp_n if False else sum(len(rf[x][0]) for x in names)} int8 boxes={fp_n}")
    print(f"count agreement (per-class thr): {cnt_exact/(n*7):.3f} | mean |diff|={cnt_abs/(n*7):.3f}")
    print(f"int8 matched same-class: {tp} | precision={tp/max(fp_n,1):.3f} | class-mismatch matches={conf} ({conf/max(fp_n,1)*100:.1f}%)")
    if drops:
        print(f"score drop on matched: mean={np.mean(drops):+.3f} p10={np.percentile(drops,10):+.3f}")
        print(f"mean IoU matched: {np.mean(ious):.3f} p10={np.percentile(ious,10):.3f}")
    print(f"display recall (FP32>=0.45 recovered by int8>=0.45): {rec45/max(tot45,1):.3f} ({rec45}/{tot45})")
    print("per-class recall of FP32 dets:", " ".join(
        f"{NAMES[k]}={per_rec[k]/per_tot[k]:.2f}" if per_tot[k] else f"{NAMES[k]}=-" for k in range(7)))
    print("aggregated counts int8 vs FP32:", " ".join(
        f"{NAMES[k]}={int(agg_i[k])}/{int(agg_f[k])}" for k in range(7)))
    print(f"images with any count difference: {img_diff}/{n}")


if __name__ == "__main__":
    main()
