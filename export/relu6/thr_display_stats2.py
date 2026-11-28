# -*- coding: utf-8 -*-
"""Per-class threshold table comparison (accepts any int8 tflite)."""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export"))
import tflite_common as C
from count_eval import NAMES, dedup, gt_counts

TABLES = {
    "e40tuned": np.array([0.30,0.30,0.30,0.30,0.50,0.30,0.45]),
    "qatTuned": np.array([0.35,0.35,0.45,0.30,0.35,0.30,0.40]),
    "D:bottle.30": np.array([0.30,0.35,0.45,0.30,0.35,0.30,0.40]),
    "E:all.30": np.array([0.30,0.30,0.30,0.30,0.30,0.30,0.40]),
}
ap = argparse.ArgumentParser(); ap.add_argument("--tflite", required=True); a = ap.parse_args()
import tensorflow as tf
C.load_eval_module()
it = tf.lite.Interpreter(model_path=str(a.tflite), num_threads=1); it.allocate_tensors()
ind = it.get_input_details()[0]; outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
names = C.eval_names(120); rows = []
for n in names:
    img = C.load_image(n); s, z = ind["quantization"]
    x = np.clip(np.round(img / s + z), -128, 127).astype(np.int8)[None]
    it.set_tensor(ind["index"], x); it.invoke(); outs = []
    for o in outd:
        y = it.get_tensor(o["index"]); qs, qz = o["quantization"]
        outs.append(((y.astype(np.float32) - qz) * qs).reshape(o["shape"][1:]))
    d = C.decode_outputs(outs, conf=0.2, iou=0.5, max_det=1000)
    b, sc, cl = dedup(d, 0.5); rows.append((sc, cl, np.array(gt_counts(n))))
for nm, thr in TABLES.items():
    nb = ex = 0
    for sc, cl, gt in rows:
        pred = np.array([int(((cl == k) & (sc >= thr[k])).sum()) for k in range(7)])
        nb += int((sc >= thr[cl]).sum()); ex += int((pred == gt).sum())
    print(f"{nm:12s} boxes/img={nb/len(rows):5.2f} per-class exact={ex/(len(rows)*7):.3f}")
