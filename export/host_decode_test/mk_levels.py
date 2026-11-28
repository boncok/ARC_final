# -*- coding: utf-8 -*-
"""Dump float32-tflite level tensors for N val images -> binary, for the C decode test."""
import argparse, json, struct
from pathlib import Path
import numpy as np, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tflite_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="export/out/model_float32.tflite")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--out", default="export/_tmp/levels.bin")
    a = ap.parse_args()
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=a.tflite, num_threads=1)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    names = C.eval_names(a.limit)
    with open(a.out, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for n in names:
            img = C.load_image(n)
            it.set_tensor(ind["index"], img[None].astype(np.float32))
            it.invoke()
            f.write(struct.pack("<i", len(outd)))
            for o in outd:
                h, w = int(o["shape"][1]), int(o["shape"][2])
                y = it.get_tensor(o["index"]).astype(np.float32).reshape(h, w, -1)
                f.write(struct.pack("<ii", h, w))
                f.write(y.tobytes())
    Path(a.out + ".names.json").write_text(json.dumps(names))
    print("[P] wrote", a.out, Path(a.out).stat().st_size, "bytes,", len(names), "imgs")


main()
