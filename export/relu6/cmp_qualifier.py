# -*- coding: utf-8 -*-
"""Head-to-head: final int8 raw-DPL model vs the qualifier champion (q_v20e, FP32).

Both sides use the SAME firmware-equivalent postprocess: bake letterbox in the
graph, decode (conf 0.20), class-aware NMS 0.50, cross-class dedup 0.50.
Two processes because torch/xpu and tensorflow live in different venvs:
  python cmp_qualifier.py --mode champ   # torch venv: save champion predictions
  python cmp_qualifier.py --mode eval    # tf venv: int8 predictions + metrics

  * 400 arbitrary test images (unlabeled): count agreement at the firmware
    answer-threshold table, box recall vs champion, precision, class mismatch,
    IoU, score delta, aggregated counts.
  * 120 labeled val_clean images: mAP under the same pipeline (leaky split,
    only meaningful as an identical-postprocess comparison).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
sys.path.insert(0, str(ROOT / "export/relu6"))
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "work"))

import tflite_common as C  # noqa: E402
from count_eval import NAMES, dedup  # noqa: E402

CHAMP = ROOT / "submission_v22/models/detect_q_v20e_best.pt"
INT8 = ROOT / "export/relu6/out/model_int8_rawq.tflite"
TESTDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/test/images")
VALDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/images")
OUT = ROOT / "work/q_relu6"
# firmware table D (logic.c)
THR = np.array([0.30, 0.35, 0.45, 0.30, 0.35, 0.30, 0.40])


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def save_res(path, res):
    d = {}
    for n, (b, s, c) in res.items():
        d[n + "_b"] = b
        d[n + "_s"] = s
        d[n + "_c"] = c
    np.savez(path, **d)


def load_res(path):
    z = np.load(path)
    return {k[:-2]: (z[k[:-2] + "_b"], z[k[:-2] + "_s"], z[k[:-2] + "_c"])
            for k in z.files if k.endswith("_b")}


def champ_mode():
    ckpt_mode(CHAMP, "champ")


def ckpt_mode(ckpt, tag):
    import torch
    from PIL import Image
    import lite_head
    from export_onnx import ExportHead

    lite_head.register()
    from ultralytics import YOLO
    dev = torch.device("xpu:0" if torch.xpu.is_available() else "cpu")
    det = YOLO(str(ckpt)).model.float().eval()
    det.fuse()
    wrapper = ExportHead(det, img_h=240, img_w=320, pad_h=8).eval().to(dev)

    def run(names, imgdir):
        res = {}
        for n in names:
            im = Image.open(imgdir / f"{n}.png").convert("RGB")
            if im.size != (320, 240):
                im = im.resize((320, 240), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)
            x = x.permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                outs = [o.float().cpu().numpy()[0] for o in wrapper(x)]
            d = C.decode_outputs(outs, conf=0.20, iou=0.50, max_det=1000)
            b, s, c = dedup(d, 0.50)
            o = np.argsort(-s)
            res[n] = (b[o], s[o], c[o])
        return res

    names = sorted(p.stem for p in TESTDIR.glob("*.png"))
    rng = np.random.default_rng(0)
    names = [names[i] for i in rng.choice(len(names), size=min(400, len(names)), replace=False)]
    save_res(OUT / f"cmp_{tag}_test.npz", run(names, TESTDIR))
    print(f"[{tag}] saved {len(names)} test preds (device={dev})", flush=True)
    vnames = [n[:-4] for n in C.eval_names(120)]
    save_res(OUT / f"cmp_{tag}_val.npz", run(vnames, VALDIR))
    print(f"[{tag}] saved {len(vnames)} val preds", flush=True)


def compare(ri, rf, names):
    n = len(names)
    cnt_exact = cnt_abs = 0
    tp = fp_n = conf = 0
    drops, ious = [], []
    agg_i, agg_f, img_diff = np.zeros(7), np.zeros(7), 0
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
    nf_tot = sum(len(rf[x][0]) for x in names)
    print(f"\nimages={n} | champ boxes={nf_tot} int8 boxes={fp_n}")
    print(f"count agreement @tableD: {cnt_exact/(n*7):.3f} | mean |diff|={cnt_abs/(n*7):.3f} | imgs with diff={img_diff}/{n}")
    print(f"int8 precision (matched/all int8): {tp/max(fp_n,1):.3f} | class mismatch={conf} ({conf/max(fp_n,1)*100:.1f}%)")
    print(f"recall of champion boxes (same-class IoU>=0.5): {tp/max(nf_tot,1):.3f}")
    if drops:
        print(f"score int8-champ on matched: mean={np.mean(drops):+.3f} p10={np.percentile(drops,10):+.3f}")
        print(f"mean IoU matched: {np.mean(ious):.3f} p10={np.percentile(ious,10):.3f}")
    print("aggregated counts int8/champ:", " ".join(f"{NAMES[k]}={int(agg_i[k])}/{int(agg_f[k])}" for k in range(7)))


def eval_mode(int8_path=INT8, itag="int8_raw"):
    import compare_int8_fp32 as H
    H.IMGDIR = TESTDIR
    rf = load_res(OUT / "cmp_champ_test.npz")
    names = sorted(rf)
    ri = H.run(int8_path, names)
    save_res(OUT / f"cmp_{itag}_test.npz", ri)
    compare(ri, rf, names)

    C.load_eval_module()
    rfv = load_res(OUT / "cmp_champ_val.npz")
    vnames = sorted(rfv)
    gt, M = C.load_gt([n + ".png" for n in vnames])
    H.IMGDIR = VALDIR
    rit = H.run(int8_path, vnames)
    save_res(OUT / f"cmp_{itag}_val.npz", rit)
    for tag, r in (("champ_fp32", rfv), (itag, rit)):
        pred = {n + ".png": {"boxes": r[n][0] * np.array([320, 240, 320, 240]),
                             "scores": r[n][1], "cls": r[n][2]} for n in vnames}
        m50, m95, _ = M.evaluate(pred, gt, f"[{tag}]")
        print(f"{tag}: mAP50={m50:.4f} mAP50-95={m95:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["champ", "eval", "ckpt"], required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--int8", default=str(INT8))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "champ":
        champ_mode()
    elif a.mode == "ckpt":
        ckpt_mode(Path(a.ckpt), a.tag or Path(a.ckpt).stem)
    else:
        eval_mode(Path(a.int8), a.tag or "int8_raw")


if __name__ == "__main__":
    main()
