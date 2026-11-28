#!/usr/bin/env python
"""Stage B: SavedModel (from onnx2tf) -> full-int8 TFLite with TF's converter.

Runs in the TF venv:  F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe

Produces int8 in / int8 out model whose three outputs are NHWC
[1,64,80,12] / [1,32,40,12] / [1,16,20,12] (ch0=p_obj, ch1..4=cx,cy,w,h in
0..1 of the 240x320 frame, ch5..11 = class probabilities).
"""
import argparse
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2], json, os, sys, time
import numpy as np
import tensorflow as tf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--savedmodel", default=str(_ROOT / "02_training/_tmp/o2t"))
    ap.add_argument("--calib", default=str(_ROOT / "02_training/quantize/calib/calib_250.npy"))
    ap.add_argument("--out", default=str(_ROOT / "02_training/models/model_int8.tflite"))
    ap.add_argument("--float_out", default=str(_ROOT / "02_training/models/model_float32.tflite"))
    ap.add_argument("--per_channel", type=int, default=1)
    ap.add_argument("--new_quantizer", type=int, default=0,
                    help="1 = converter.experimental_new_quantizer (MLIR quantizer)")
    ap.add_argument("--int16", type=int, default=0,
                    help="1 = int16 activations + int8 weights (needs int16 IO)")
    ap.add_argument("--meta_out", default="",
                    help="where to write IO metadata (default: <out dir>/tflite_io_meta.json)")
    a = ap.parse_args()

    calib = np.load(a.calib)
    print("calib", calib.shape, calib.dtype)
    n = calib.shape[0]

    converter = tf.lite.TFLiteConverter.from_saved_model(a.savedmodel)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def rep():
        for i in range(n):
            yield [calib[i : i + 1]]

    converter.representative_dataset = rep
    if a.int16:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        converter.inference_input_type = tf.int16
        converter.inference_output_type = tf.int16
    else:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    converter._experimental_disable_per_channel = not bool(a.per_channel)
    if a.new_quantizer:
        converter.experimental_new_quantizer = True
        print("quantizer: experimental_new_quantizer = True")
    t0 = time.time()
    buf = converter.convert()
    dt = time.time() - t0
    with open(a.out, "wb") as f:
        f.write(buf)
    print("int8 tflite written", a.out, "bytes", len(buf), "%.1f MB" % (len(buf) / 1e6), "in %.1fs" % dt)

    # also emit the float32 reference tflite for cross-checks
    try:
        cf = tf.lite.TFLiteConverter.from_saved_model(a.savedmodel)
        fb = cf.convert()
        with open(a.float_out, "wb") as f:
            f.write(fb)
        print("float32 tflite written", a.float_out, "bytes", len(fb))
    except Exception as e:  # non fatal
        print("float32 export failed:", e)

    # dump input/output quant params
    it = tf.lite.Interpreter(model_path=a.out)
    it.allocate_tensors()
    meta = {
        "input": [
            {"name": d["name"], "shape": d["shape"].tolist(), "dtype": str(d["dtype"]),
             "scale": float(d["quantization"][0]), "zero_point": int(d["quantization"][1])}
            for d in it.get_input_details()
        ],
        "outputs": [
            {"name": d["name"], "shape": d["shape"].tolist(), "dtype": str(d["dtype"]),
             "scale": float(d["quantization"][0]), "zero_point": int(d["quantization"][1])}
            for d in it.get_output_details()
        ],
        "bytes": len(buf),
        "per_channel": bool(a.per_channel),
        "calib_n": int(n),
        "new_quantizer": bool(a.new_quantizer),
    }
    mp = a.meta_out or os.path.join(os.path.dirname(a.out), "tflite_io_meta.json")
    with open(mp, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
