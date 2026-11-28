# -*- coding: utf-8 -*-
"""Simulate the firmware answer path on host for a few images.

Runs the int8 tflite at the firmware floor (conf 0.20), applies the firmware
same_object dedup (cross-class 0.50 IoU / 0.55 min-size center distance), writes
a dets file and calls the real logic.c via work/q_relu6/answer_probe.

Usage:
  python export/relu6/sim_answer.py img_1542 img_0265 img_0151 img_0087
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C  # noqa: E402
from count_eval import NAMES, dedup  # noqa: E402

TFLITE = ROOT / "export/relu6/out/model_int8_relu6e40.tflite"
IMGDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/test/images")
TMP = ROOT / "work/q_relu6/tmp"
PROBE = TMP / "answer_probe.exe"
CONF = 0.20


def build_probe():
    if PROBE.exists():
        return
    src = ROOT / "work/q_relu6/answer_probe.c"
    log = ROOT / "firmware/baseline/main/logic.c"
    cmd = ["gcc", "-O2", "-o", str(PROBE), str(src), str(log),
           "-I", str(ROOT / "firmware/baseline/main")]
    subprocess.run(cmd, check=True)


def dets_for(path, it, ind, outd):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (320, 240):
        im = im.resize((320, 240), Image.BILINEAR)
    img = np.asarray(im, dtype=np.float32) / 255.0
    scale, zp = ind["quantization"]
    x = np.clip(np.round(img / scale + zp), -128, 127).astype(np.int8)[None]
    it.set_tensor(ind["index"], x)
    it.invoke()
    outs = []
    for o in outd:
        y = it.get_tensor(o["index"])
        s, z = o["quantization"]
        outs.append(((y.astype(np.float32) - z) * s).reshape(o["shape"][1:]))
    if len(outd) == 6:
        from raw_decode import decode_raw_outputs
        d = decode_raw_outputs(outs, conf=CONF, iou=0.50)
    else:
        d = C.decode_outputs(outs, conf=CONF, iou=0.50, max_det=1000)
    bx, sc, cl = dedup(d, 0.50)
    order = np.argsort(-sc)
    return [(int(cl[i]), float(sc[i]), *[float(v) for v in bx[i]]) for i in order]


def main():
    ap_args = sys.argv[1:]
    tflite = TFLITE
    if "--tflite" in ap_args:
        i = ap_args.index("--tflite")
        tflite = Path(ap_args[i + 1]).resolve()
        del ap_args[i:i + 2]
    names = ap_args or ["img_1542"]
    build_probe()
    import tensorflow as tf
    C.load_eval_module()
    it = tf.lite.Interpreter(model_path=str(tflite), num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    for n in names:
        p = IMGDIR / f"{n}.png"
        dets = dets_for(p, it, ind, outd)
        df = TMP / f"{n}.dets"
        with open(df, "w") as f:
            for c, s, x1, y1, x2, y2 in dets:
                f.write(f"{c} {s:.4f} {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}\n")
        print(f"[{n}] {len(dets)} dets >= {CONF}; display(>=0.45)={sum(s>=0.45 for _,s,*_ in dets)}")
        for c, s, *b in dets[:12]:
            print(f"   {NAMES[c]:8s} {s:.3f}")
        for intent, q in [("LIST", "co may loai vat the trong anh"),
                          ("COUNT", "co bao nhieu coc"),
                          ("COUNT", "co bao nhieu chai"),
                          ("COUNT", "co bao nhieu xe do choi")]:
            out = subprocess.run([str(PROBE), str(intent), q, str(df)],
                                 capture_output=True, text=True, encoding="utf-8").stdout.strip()
            print(f"   {intent:5s} '{q}': {out}")


if __name__ == "__main__":
    main()
