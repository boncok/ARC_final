# -*- coding: utf-8 -*-
"""STAGE B2 (tfvenv): int8 TFLite + FP32 ONNX evaluation vs torch, timing, ops, arena.

Usage: python export/eval_tflite.py --tflite export/out/model_int8.tflite --onnx export/out/model.onnx
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "export"))


def log(*a):
    print("[B2]", *a, flush=True)


TFLM_RESOLVER = {
    "CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
    "FULLY_CONNECTED": "AddFullyConnected", "MAX_POOL_2D": "AddMaxPool2D",
    "AVERAGE_POOL_2D": "AddAveragePool2D", "ADD": "AddAdd", "SUB": "AddSub",
    "MUL": "AddMul", "DIV": "AddDiv", "SOFTMAX": "AddSoftmax", "LOGISTIC": "AddLogistic",
    "PAD": "AddPad", "PADV2": "AddPadV2", "RESHAPE": "AddReshape", "TRANSPOSE": "AddTranspose",
    "CONCATENATION": "AddConcatenation", "STRIDED_SLICE": "AddStridedSlice",
    "SLICE": "AddSlice", "SPLIT": "AddSplit", "SPLIT_V": "AddSplitV", "GATHER": "AddGather",
    "GATHER_ND": "AddGatherNd", "MEAN": "AddMean", "SUM": "AddSum", "REDUCE_MAX": "AddReduceMax",
    "QUANTIZE": "AddQuantize", "DEQUANTIZE": "AddDequantize", "RELU": "AddRelu",
    "RELU6": "AddRelu6", "LEAKY_RELU": "AddLeakyRelu", "PRELU": "AddPRelu",
    "RESIZE_BILINEAR": "AddResizeBilinear", "RESIZE_NEAREST_NEIGHBOR": "AddResizeNearestNeighbor",
    "BATCH_MATMUL": "AddBatchMatMul", "CAST": "AddCast", "LESS": "AddLess",
    "GREATER": "AddGreater", "EQUAL": "AddEqual", "NEG": "AddNeg", "ABS": "AddAbs",
    "SQRT": "AddSqrt", "EXP": "AddExp", "LOG": "AddLog", "MAXIMUM": "AddMaximum",
    "MINIMUM": "AddMinimum", "SQUARED_DIFFERENCE": "AddSquaredDifference",
    "TANH": "AddTanh", "SHAPE": "AddShape", "PACK": "AddPack", "UNPACK": "AddUnpack",
    "SPACE_TO_DEPTH": "AddSpaceToDepth", "DEPTH_TO_SPACE": "AddDepthToSpace",
    "L2_NORMALIZATION": "AddL2Normalization", "ARG_MAX": "AddArgMax", "ARG_MIN": "AddArgMin",
    "TOPK_V2": "AddTopKV2", "SELECT": "AddSelect", "SELECT_V2": "AddSelectV2",
    "FLOOR_DIV": "AddFloorDiv", "FLOOR_MOD": "AddFloorMod", "REDUCE_MIN": "AddReduceMin",
    "REDUCE_SUM": "AddReduceSum", "HARD_SWISH": "AddHardSwish", "ELU": "AddElu",
}


def tflite_arena_and_weights(path):
    """Lifetime-based arena estimate (TFLM reuses buffers; a plain sum is ~13x too big)."""
    from tflite_arena import analyze
    a = analyze(path)
    n = a["n_tensors"]
    return {"arena_estimate_bytes": a["arena_estimate_bytes"],
            "arena_estimate_kb": a["arena_estimate_kb"],
            "peak_live_tensor_bytes": a["peak_live_tensor_bytes"],
            "peak_at_op": a["peak_at_op"],
            "tensor_meta_bytes": a["tensor_meta_bytes"],
            "non_const_tensor_bytes_naive_sum": a["non_const_tensor_bytes_naive"],
            "const_buffer_bytes": a["const_weight_bytes"],
            "n_tensors": n, "n_operators": a["n_operators"],
            "note": "peak live tensor bytes + TfLiteTensor metadata (%d B/tensor) + 10%% margin; "
                    "TFLM GreedyMemoryPlanner may do slightly better/worse" % (a["tensor_meta_bytes"] // max(n, 1))}


def collect_ops(tflite_path):
    """Op list straight from the flatbuffer schema (no XNNPACK delegate noise)."""
    import tensorflow as tf
    try:
        it = tf.lite.Interpreter(
            model_path=str(tflite_path),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
        det = it._get_ops_details()
        ops = [d["op_name"] for d in det]
        if ops and all(o != "DELEGATE" for o in ops):
            return ops
    except Exception:
        pass
    from tensorflow.lite.python import schema_py_generated as schema
    builtin = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if isinstance(v, int)}
    buf = Path(tflite_path).read_bytes()
    m = schema.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    out = []
    for i in range(sg.OperatorsLength()):
        oc = sg.Operators(i).OpcodeIndex()
        code = int(m.OperatorCodes(oc).BuiltinCode())
        out.append(builtin.get(code, "OP_%d" % code))
    return out


def run_tflite(tflite_path, names, threads=1):
    import tensorflow as tf
    import tflite_common as C
    it = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=threads)
    it.allocate_tensors()
    ind = it.get_input_details()[0]
    # levels come back in graph order; sort by H desc -> 64x80, 32x40, 16x20
    outd = sorted(it.get_output_details(), key=lambda d: -int(d["shape"][1]))
    is_int8 = ind["dtype"] in (np.int8, np.int16)
    scale, zp = ind["quantization"]
    log(f"input {ind['name']} {ind['shape']} {ind['dtype']} scale={scale:.7f} zp={zp} int8={is_int8}")
    preds, times, inv_times = {}, [], []
    for k, n in enumerate(names):
        img = C.load_image(n)
        x = img
        if is_int8:
            info = np.iinfo(ind["dtype"])
            x = np.clip(np.round(img / scale + zp), info.min, info.max).astype(ind["dtype"])
        x = x[None]
        t0 = time.perf_counter()
        it.set_tensor(ind["index"], x)
        it.invoke()
        t1 = time.perf_counter()
        outs = []
        for o in outd:
            y = it.get_tensor(o["index"])
            if o["dtype"] in (np.int8, np.int16):
                s, z = o["quantization"]
                y = (y.astype(np.float32) - z) * s
            y = np.asarray(y, dtype=np.float32).reshape(o["shape"][1], o["shape"][2], o["shape"][3])
            outs.append(y)
        preds[n] = C.decode_outputs(outs)
        t2 = time.perf_counter()
        inv_times.append(t1 - t0); times.append(t2 - t0)
        if k == 0:
            first = outs
    log(f"tflite: {np.mean(times)*1000:.2f} ms/img end-to-end (invoke {np.mean(inv_times)*1000:.2f} ms), "
        f"{len(names)} imgs")
    log("tflite output order:", [(o["name"], o["shape"].tolist()) for o in outd])
    return preds, {"ms_per_image_end2end": float(np.mean(times) * 1000),
                   "ms_per_image_invoke_only": float(np.mean(inv_times) * 1000)}, first, outd


def run_onnx(onnx_path, names):
    import onnxruntime as ort
    import tflite_common as C
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    log("onnx input", inp.name, inp.shape)
    preds, times = {}, []
    for k, n in enumerate(names):
        img = C.load_image(n)
        x = img.transpose(2, 0, 1)[None].astype(np.float32)
        t0 = time.perf_counter()
        outs = sess.run(None, {inp.name: x})
        outs = [np.asarray(o, np.float32).reshape(o.shape[1], o.shape[2], o.shape[3]) for o in outs]
        preds[n] = C.decode_outputs(outs)
        times.append(time.perf_counter() - t0)
        if k == 0:
            first = outs
    log(f"onnx fp32: {np.mean(times)*1000:.2f} ms/img (session.run only), {len(names)} imgs")
    return preds, {"ms_per_image_end2end": float(np.mean(times) * 1000)}, first


def parity(ref_npz, first_outs, first_name, onnx_first):
    z = np.load(ref_npz)
    res = {}
    for i, o in enumerate(onnx_first):
        key = f"{first_name}_p{i}"
        if key in z.files:
            r = z[key]
            res[f"onnx_vs_torch_p{i}"] = {"max_abs": float(np.max(np.abs(o - r))),
                                          "mean_abs": float(np.mean(np.abs(o - r)))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="export/out/model_int8.tflite")
    ap.add_argument("--onnx", default="export/out/model.onnx")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--outdir", default="export/out")
    ap.add_argument("--skip-onnx", action="store_true")
    a = ap.parse_args()
    outdir = ROOT / a.outdir if not Path(a.outdir).is_absolute() else Path(a.outdir)
    import tflite_common as C

    names = C.eval_names(a.limit)
    gt, M = C.load_gt(names)
    names = [n for n in names if n in gt]
    log(f"eval images: {len(names)}")

    tpred = C.load_preds(outdir / "pred_fp32_torch.npz")
    tpred = {k: v for k, v in tpred.items() if k in gt}

    tfl_path = Path(a.tflite) if Path(a.tflite).is_absolute() else ROOT / a.tflite
    info_path = outdir / "model_info.json"
    if not info_path.exists():
        import tflite_common as CC
        ops = collect_ops(tfl_path)
        meta = json.loads((outdir / "export_meta.json").read_text())
        info = {
            "tflite_bytes": int(tfl_path.stat().st_size),
            "tflite_mb": round(tfl_path.stat().st_size / 1e6, 4),
            "ops": ops,
            "ops_unique": sorted(set(ops)),
            "params": meta.get("params"),
            "weights": meta.get("weights"),
            "input": meta.get("input"),
            "outputs": meta.get("outputs"),
        }
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    ipred, itime, ifirst, outd = run_tflite(tfl_path, names)
    C.save_preds(outdir / "pred_int8_tflite.npz", ipred)
    opred, otime, ofirst = {}, {}, None
    if not a.skip_onnx:
        onnx_p = Path(a.onnx) if Path(a.onnx).is_absolute() else ROOT / a.onnx
        opred, otime, ofirst = run_onnx(onnx_p, names)
        C.save_preds(outdir / "pred_fp32_onnx.npz", opred)

    t50, t5095, _ = M.evaluate(tpred, gt, "[B2] torch FP32")
    i50, i5095, iper = M.evaluate(ipred, gt, "[B2] tflite int8")
    o50 = o5095 = None
    if opred:
        o50, o5095, _ = M.evaluate(opred, gt, "[B2] onnx FP32")

    res = {
        "n_images": len(names),
        "map50": {"torch_fp32": t50, "onnx_fp32": o50, "tflite_int8": i50},
        "map50_95": {"torch_fp32": t5095, "onnx_fp32": o5095, "tflite_int8": i5095},
        "delta_int8_vs_torch": i50 - t50,
        "delta_int8_vs_onnx": (i50 - o50) if o50 is not None else None,
        "ms_per_image": {"torch_end2end_cpu": (json.loads((outdir / "metrics_fp32_torch.json").read_text())
                                               ["ms_per_image_end2end"] if (outdir / "metrics_fp32_torch.json").exists() else None),
                         "onnx_fp32": otime, "tflite_int8": itime},
        "tflite": json.loads((outdir / "model_info.json").read_text()),
        "per_class_ap50_int8": {str(k): v for k, v in iper.items() if v is not None},
    }
    try:
        res["arena_estimate"] = tflite_arena_and_weights(outdir / "model_int8.tflite")
    except Exception as e:
        res["arena_estimate_error"] = repr(e)
    if ofirst is not None:
        res["parity_onnx_vs_torch"] = parity(outdir / "ref_torch.npz", ofirst, names[0], ofirst)
    # int8 vs fp32 output parity on first image (probabilities / normalized coords)
    if ifirst is not None and ofirst is not None:
        d = [float(np.mean(np.abs(x - y))) for x, y in zip(ifirst, ofirst)]
        res["parity_int8_vs_onnx_mean_abs"] = d

    ops = res["tflite"]["ops"]
    missing = [o for o in ops if o not in TFLM_RESOLVER]
    res["tflm_ops"] = {o: TFLM_RESOLVER.get(o) for o in ops}
    res["tflm_unsupported"] = missing
    (outdir / "verify_int8.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    log("=== SUMMARY ===")
    log(f"mAP50 torch={t50:.4f} onnx={o50 if o50 is None else round(o50,4)} int8={i50:.4f} "
        f"delta(int8-torch)={i50-t50:+.4f}")
    log(f"mAP50-95 torch={t5095:.4f} int8={i5095:.4f} delta={i5095-t5095:+.4f}")
    log(f"size={res['tflite']['tflite_bytes']/1e6:.3f} MB  ms/img int8={itime['ms_per_image_end2end']:.1f}")
    log("ops (unique):", sorted(set(ops)))
    log("TFLM unsupported:", missing or "none")
    log("arena:", res.get("arena_estimate"))


if __name__ == "__main__":
    main()