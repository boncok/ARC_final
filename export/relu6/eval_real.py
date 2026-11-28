# -*- coding: utf-8 -*-
"""Real-domain evaluation: FP32 torch checkpoint or int8 tflite on arbitrary dirs.

Splits:
  val320 : in-domain clean holdout (val_clean names inside qualifiers/train)
  coco   : COCO val2017 holdout images converted to our 5 classes (real photos)

Usage (torch venv, xpu):
  python export/relu6/eval_real.py torch --ckpt export/relu6/qat_sup_coco.pt \
      --tag coco_coco --split coco
Usage (tf venv):
  python export/relu6/eval_real.py int8 --tflite export/relu6/out/model_int8_x.tflite \
      --tag coco_coco --split coco
  python export/relu6/eval_real.py metric --split coco work/q_relu6/real_*.npz
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("export", "export/relu6", "solution/lib", "solution/scripts", "work"):
    sys.path.insert(0, str(ROOT / p))

import tflite_common as C  # noqa: E402

OUT = ROOT / "work/q_relu6"
THR = np.array([float(x) for x in os.environ.get("THR_D", "0.30,0.35,0.45,0.30,0.35,0.30,0.40").split(",")])  # firmware table D (env THR_D overrides)
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
SPLITS = {
    "val320": dict(img=Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/images"),
                   lab=Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/labels"),
                   ext=".png", names=None),
    "coco": dict(img=ROOT / "work/coco/images/val", lab=ROOT / "work/coco/labels/val",
                 ext=".jpg", names=None),
    "web": dict(img=ROOT / "work/webdata/ds/images/val", lab=ROOT / "work/webdata/ds/labels/val",
                ext=".jpg", names=None),
    "synth": dict(img=ROOT / "work/synth/320x240/images/val", lab=ROOT / "work/synth/320x240/labels/val",
                  ext=".jpg", names=None),
    "val8": dict(img=ROOT / "work/webval8/images", lab=ROOT / "work/webval8/labels",
                 ext=".jpg", names=None),
    "synth3": dict(img=ROOT / "work/synth3/320x240/images/val", lab=ROOT / "work/synth3/320x240/labels/val",
                   ext=".jpg", names=None),
    "synth2": dict(img=ROOT / "work/synth2/320x240/images/val", lab=ROOT / "work/synth2/320x240/labels/val",
                   ext=".jpg", names=None),
    "web9": dict(img=ROOT / "work/web9/images/val", lab=ROOT / "work/web9/labels/val",
                 ext=".jpg", names=None),
    "synth384": dict(img=ROOT / "work/synth/384x288/images/val", lab=ROOT / "work/synth/384x288/labels/val",
                    ext=".jpg", names=None),
}


def split_files(split):
    s = SPLITS[split]
    files = sorted(s["img"].glob("*" + s["ext"]))
    if split == "val320":
        keep = set(n[:-4] for n in C.eval_names(320))
        files = [f for f in files if f.stem in keep]
    return files


def preprocess(path, w=320, h=240):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def run_torch(ckpt, split, w=320, h=240):
    import torch
    import torch.nn as nn
    import lite_head
    from ultralytics.nn.modules.conv import Conv

    Conv.default_act = nn.ReLU6(inplace=True)
    lite_head.register()
    from ultralytics import YOLO
    from export_onnx import ExportHead

    dev = torch.device("xpu:0" if torch.xpu.is_available() else "cpu")
    det = YOLO(str(ckpt)).model.float().eval()
    nrelu = sum(1 for m in det.modules() if isinstance(m, nn.ReLU6))
    print(f"[torch] {Path(ckpt).name}: ReLU6 modules={nrelu} device={dev}", flush=True)
    det.fuse()
    pad_h = ((h + 31) // 32 * 32 - h) // 2
    wrapper = ExportHead(det, img_h=h, img_w=w, pad_h=pad_h, raw_dfl=True).eval().to(dev)
    from raw_decode import decode_raw_outputs
    from count_eval import dedup

    res = {}
    files = split_files(split)
    for f in files:
        x = torch.from_numpy(preprocess(f, w, h)).permute(2, 0, 1)[None].to(dev)
        with torch.no_grad():
            outs = [o.float().cpu().numpy()[0] for o in wrapper(x)]
        if len(outs) == 6:
            d = decode_raw_outputs(outs, conf=0.20, iou=0.50, img_w=w, img_h=h, pad=pad_h)
        else:
            d = C.decode_outputs(outs, conf=0.20, iou=0.50, max_det=1000)
        b, s, c = dedup(d, 0.50, w, h)
        o = np.argsort(-s)
        res[f.stem] = (b[o], s[o], c[o])
    return res


def run_int8(tflite, split, w=320, h=240):
    pad_h = ((h + 31) // 32 * 32 - h) // 2
    import tensorflow as tf
    from raw_decode import decode_raw_outputs
    from count_eval import dedup

    it = tf.lite.Interpreter(model_path=str(tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    q = ind["dtype"] in (np.int8, np.int16)
    print(f"[int8] {Path(tflite).name}: outputs={len(outd)} input_q={ind['dtype']}", flush=True)
    res = {}
    for f in split_files(split):
        img = preprocess(f, w, h)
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
            fv = (y.astype(np.float32) - qz) * qs if o["dtype"] in (np.int8, np.int16) else y.astype(np.float32)
            outs.append(fv.reshape(o["shape"][1:]))
        if len(outs) == 6:
            d = decode_raw_outputs(outs, conf=0.20, iou=0.50, img_w=w, img_h=h, pad=pad_h)
        else:
            d = C.decode_outputs(outs, conf=0.20, iou=0.50, max_det=1000)
        b, s, c = dedup(d, 0.50, w, h)
        o = np.argsort(-s)
        res[f.stem] = (b[o], s[o], c[o])
    return res, (len(outd) == 6)


def save_npz(path, res):
    d = {}
    for k, (b, s, c) in res.items():
        d[k + "_b"], d[k + "_s"], d[k + "_c"] = b, s, c
    np.savez(path, **d)


def load_npz(path):
    z = np.load(path)
    return {k[:-2]: (z[k[:-2] + "_b"], z[k[:-2] + "_s"], z[k[:-2] + "_c"])
            for k in z.files if k.endswith("_b")}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def metric(split, npz_paths, w=320, h=240):
    C.load_eval_module()
    s = SPLITS[split]
    m = C.load_eval_module()
    gt_png_all = m.load_gt(s["img"], s["lab"])
    cls_eval = [0, 1, 2, 3, 4] if split == "coco" else list(range(7))
    for p in npz_paths:
        p = Path(p)
        if not p.is_absolute():
            p = ROOT / p
        r = load_npz(p)
        tag = p.stem.replace("real_", "")
        keep = set(n + ".png" for n in r)
        gt_png = {k: v for k, v in gt_png_all.items() if k in keep}
        gt = {k[:-4]: v for k, v in gt_png.items()}
    scale = np.array([w / 320.0, h / 240.0, w / 320.0, h / 240.0])
    for g in gt.values():
        g["boxes"] = g["boxes"] * scale
        pred = {n + ".png": {"boxes": r[n][0] * np.array([w, h, w, h]),
                             "scores": r[n][1], "cls": r[n][2]} for n in r}
        m50, m95, _ = m.evaluate(pred, gt_png, f"[{tag}]")
        exact = mae = n_pairs = 0.0
        per_ex = np.zeros(7); per_n = np.zeros(7)
        tp = fp = fn = 0
        pred_cnt = np.zeros(7); gt_cnt = np.zeros(7)
        for n, (b, sc, c) in r.items():
            g = gt[n]
            b = b * np.array([w, h, w, h])
            gb = np.asarray(g["boxes"], dtype=np.float64).reshape(-1, 4)
            gc = np.asarray(g["cls"], dtype=np.int64)
            for k in range(7):
                pi = int(((c == k) & (sc >= THR[k])).sum())
                gi = int((gc == k).sum())
                per_ex[k] += int(pi == gi); per_n[k] += 1
                pred_cnt[k] += pi; gt_cnt[k] += gi
                if k in cls_eval:
                    exact += int(pi == gi); mae += abs(pi - gi); n_pairs += 1
            used = np.zeros(len(gb), bool)
            for i in np.argsort(-sc):
                if sc[i] < THR[c[i]]:
                    continue
                best, bj = 0.5, -1
                for j in range(len(gb)):
                    if used[j] or gc[j] != c[i]:
                        continue
                    v = iou(b[i], gb[j])
                    if v > best:
                        best, bj = v, j
                if bj >= 0:
                    used[bj] = True; tp += 1
                else:
                    fp += 1
            fn += int((~used).sum())
        print(f"{tag}: mAP50={m50:.4f} mAP50-95={m95:.4f} | "
              f"count-exact={exact/max(n_pairs,1):.3f} MAE={mae/max(n_pairs,1):.3f} | "
              f"box P={tp/max(tp+fp,1):.3f} R={tp/max(tp+fn,1):.3f}")
        print("   per-class exact: " + " ".join(f"{NAMES[k]}={per_ex[k]/max(per_n[k],1):.2f}" for k in range(7)))
        print("   pred/gt counts : " + " ".join(f"{NAMES[k]}={int(pred_cnt[k])}/{int(gt_cnt[k])}" for k in range(7)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["torch", "int8", "metric"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--ckpt"); ap.add_argument("--tflite"); ap.add_argument("--tag")
    ap.add_argument("--split", default="coco", choices=list(SPLITS))
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=240)
    a = ap.parse_args()
    if a.mode == "metric":
        metric(a.split, a.rest, a.w, a.h)
        return
    assert a.tag, "--tag required"
    if a.mode == "torch":
        res = run_torch(a.ckpt, a.split, a.w, a.h)
    else:
        res, _ = run_int8(a.tflite, a.split, a.w, a.h)
    out = OUT / f"real_{a.tag}_{a.split}.npz"
    save_npz(out, res)
    print(f"saved {out} ({len(res)} images)", flush=True)


if __name__ == "__main__":
    main()
