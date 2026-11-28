# -*- coding: utf-8 -*-
"""Arena (tensor-arena) size estimate for a TFLite model, TFLM-style.

TFLM allocates ONE arena for all non-constant tensors and reuses buffers whose
lifetimes do not overlap (GreedyMemoryPlanner). A naive sum of every tensor is
therefore far too pessimistic. Here we compute:

  peak = max over op-index of sum(aligned(byte_size(t))) for t live at that op

A tensor is live from the op that produces it (or op 0 if it is a model input)
until the last op that consumes it. Alignment 16 bytes (ESP32-S3 DMA/cache).
We then add TensorFlow-Lite-Micro per-tensor metadata (TfLiteTensor struct,
~112 B on xtensa) and a 10% safety margin, and round up to KB.
"""
import math
from pathlib import Path

import numpy as np

TYPE_BYTES = {0: 4, 1: 2, 2: 4, 3: 1, 4: 8, 5: 8, 6: 1, 7: 2, 8: 4, 9: 1, 10: 4,
              11: 4, 12: 2, 13: 4, 14: 1, 15: 8, 16: 1, 17: 4, 18: 8, 19: 1}
ALIGN = 16
TENSOR_META_BYTES = 112


def _aligned(n):
    return int(math.ceil(n / ALIGN) * ALIGN)


def analyze(tflite_path):
    from tensorflow.lite.python import schema_py_generated as schema
    buf = Path(tflite_path).read_bytes()
    m = schema.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    n_t = sg.TensorsLength()
    n_op = sg.OperatorsLength()

    tensors = []
    for i in range(n_t):
        t = sg.Tensors(i)
        shp = [t.Shape(j) for j in range(t.ShapeLength())]
        n = 1
        for d in shp:
            n *= int(d)
        nbytes = n * TYPE_BYTES.get(int(t.Type()), 4)
        bidx = int(t.Buffer())
        is_const = bidx != 0 and m.Buffers(bidx).DataLength() > 0
        tensors.append(dict(i=i, shape=shp, bytes=nbytes, const=is_const,
                            name=t.Name().decode() if t.Name() else str(i)))

    first = [10 ** 9] * n_t
    last = [-1] * n_t
    op_outs, op_ins = [], []
    for oi in range(n_op):
        op = sg.Operators(oi)
        ins = [int(op.Inputs(k)) for k in range(op.InputsLength())]
        outs = [int(op.Outputs(k)) for k in range(op.OutputsLength())]
        op_ins.append(ins)
        op_outs.append(outs)
        for t in ins:
            if t >= 0:
                first[t] = min(first[t], oi)
                last[t] = max(last[t], oi)
        for t in outs:
            if t >= 0:
                first[t] = min(first[t], oi)
                last[t] = max(last[t], oi)
    # graph inputs that are never consumed stay live
    for t in range(n_t):
        if first[t] == 10 ** 9:
            first[t] = 0
            last[t] = max(last[t], 0)

    peak = 0
    peak_at = -1
    live_sizes = []
    for oi in range(n_op):
        s = 0
        for t in range(n_t):
            if tensors[t]["const"]:
                continue
            if first[t] <= oi <= last[t]:
                s += _aligned(tensors[t]["bytes"])
        live_sizes.append(s)
        if s > peak:
            peak, peak_at = s, oi

    tot_nonconst = sum(_aligned(t["bytes"]) for t in tensors if not t["const"])
    const_bytes = sum(int(m.Buffers(t["i"]).DataLength()) for t in [])
    # constant (weight) bytes actually referenced
    const_bytes = 0
    for t in tensors:
        if t["const"]:
            b = sg.Tensors(t["i"]).Buffer()
            const_bytes += int(m.Buffers(b).DataLength())

    meta = TENSOR_META_BYTES * n_t
    est = peak + meta
    est_margin = int(est * 1.10)
    # scratch buffers for CONV_2D/DW conv (im2col/accumulator) are small on TFLM
    return dict(
        n_tensors=n_t, n_operators=n_op,
        non_const_tensor_bytes_naive=tot_nonconst,
        peak_live_tensor_bytes=peak, peak_at_op=peak_at,
        tensor_meta_bytes=meta,
        arena_estimate_bytes=est_margin,
        arena_estimate_kb=int(math.ceil(est_margin / 1024)),
        const_weight_bytes=const_bytes,
    )


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("tflite")
    a = ap.parse_args()
    r = analyze(a.tflite)
    print(json.dumps(r, indent=2))
    print("suggest DET_ARENA_KB =", int(math.ceil(r["arena_estimate_kb"] / 512.0) * 512))


if __name__ == "__main__":
    main()
