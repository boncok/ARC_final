# -*- coding: utf-8 -*-
"""Per-layer int8 SQNR via TF QuantizationDebugger (finds the ops that break mAP)."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--savedmodel", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    calib = np.load(a.calib)[: a.n]
    print("calib", calib.shape, flush=True)

    def rep():
        for i in range(len(calib)):
            yield [calib[i : i + 1]]

    conv = tf.lite.TFLiteConverter.from_saved_model(a.savedmodel)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8

    dbg = tf.lite.experimental.QuantizationDebugger(converter=conv, debug_dataset=rep)
    dbg.run()
    stats = dbg.layer_statistics
    keys = list(next(iter(stats.values())).keys()) if stats else []
    print("metric keys:", keys, "layers:", len(stats), flush=True)

    def rel(k):
        s = stats[k]
        sd = float(s.get("stddev", 0.0)) or 1e-12
        return float(s.get("mean_error", 0.0)) / sd

    order = sorted(stats, key=rel, reverse=True)
    print(f"{'rel_err':>9s} {'mean_err':>10s} {'stddev':>10s} {'max_err':>10s}  layer")
    for k in order[:40]:
        s = stats[k]
        print(f"{rel(k):9.4f} {float(s.get('mean_error',0)):10.5f} "
              f"{float(s.get('stddev',0)):10.4f} {float(s.get('max_abs_error',0)):10.4f}  {k}")
    if a.out:
        Path(a.out).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
