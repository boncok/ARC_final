# -*- coding: utf-8 -*-
"""Dump per-tensor quantisation ranges + producing op/shape for an int8 .tflite."""
import argparse
from pathlib import Path

from tensorflow.lite.python import schema_py_generated as schema


def tname(t):
    return t.Name().decode() if t.Name() else "?"


def tshape(t):
    return [int(t.Shape(i)) for i in range(t.ShapeLength())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    buf = Path(a.tflite).read_bytes()
    m = schema.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    builtin = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if isinstance(v, int)}

    producer = {}
    for oi in range(sg.OperatorsLength()):
        op = sg.Operators(oi)
        code = int(m.OperatorCodes(op.OpcodeIndex()).BuiltinCode())
        for k in range(op.OutputsLength()):
            producer[int(op.Outputs(k))] = (builtin.get(code, f"OP{code}"), oi)
    custom = {}
    for ci in range(m.OperatorCodesLength()):
        oc = m.OperatorCodes(ci)
        if oc.CustomCode():
            custom[int(oc.CustomCode())] = oc.CustomCode().decode()

    rows = []
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        q = t.Quantization()
        if q is None or q.ScaleLength() == 0 or t.Type() != schema.TensorType.INT8:
            continue
        s = float(q.Scale(0)); z = int(q.ZeroPoint(0)) if q.ZeroPointLength() else 0
        prod = producer.get(i, ("input", -1))
        rows.append((s * 255.0, s, z, i, tname(t), tshape(t), prod))
    rows.sort(key=lambda x: -x[0])
    print(f"{'range':>9s} {'scale':>8s} {'zp':>4s} {'idx':>5s}  {'op':16s} shape         name")
    for r, s, z, i, n, sh, (op, oi) in rows[: a.top]:
        print(f"{r:9.2f} {s:8.5f} {z:4d} {i:5d}  {op:16s} {str(sh):14s} {n}")


if __name__ == "__main__":
    main()
