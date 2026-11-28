# -*- coding: utf-8 -*-
"""Stage A2: onnxsim -> static Pad + constant folding.

onnx2tf mis-lowers the dynamic Pad of the raw export (conv1 gets 19 input
channels). After simplification the Pad uses a constant int64 paddings
initializer [0,0,8,0,0,0,8,0] and the graph converts cleanly (846 -> 494 nodes).
"""
import argparse
import sys
from pathlib import Path

import onnx
import onnxsim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="export/out/model.onnx")
    ap.add_argument("--out", dest="dst", default="export/out/model_sim.onnx")
    ap.add_argument("--shape", default="1,3,240,320", help="static NCHW input shape")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    m = onnx.load(str(src))
    n0 = len(m.graph.node)
    shape = [int(v) for v in a.shape.split(",")]
    m2, ok = onnxsim.simplify(m, overwrite_input_shapes={"images": shape})
    if not ok:
        print("[A2] onnxsim check FAILED", file=sys.stderr)
        return 1
    onnx.save(m2, str(dst))
    print(f"[A2] {src.name}: {n0} nodes -> {dst.name}: {len(m2.graph.node)} nodes, "
          f"{dst.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
