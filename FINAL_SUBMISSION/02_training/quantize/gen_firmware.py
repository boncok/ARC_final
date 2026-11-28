# -*- coding: utf-8 -*-
"""Generate main/model_config.h (+ det_model.h) for the baseline firmware from the
int8 .tflite actually produced by the pipeline: real op list -> RESOLVER_SIZE /
REGISTER_OPS, lifetime-based arena estimate -> DET_ARENA_KB, real IO -> DET_* macros.
Run inside the TF venv (needs tensorflow for the flatbuffer schema)."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "export"))
from tflite_arena import analyze  # noqa: E402

# BuiltinCode name -> MicroMutableOpResolver method (esp-tflite-micro v1.3-ish API)
RESOLVER = {
    "ADD": "AddAdd",
    "AVERAGE_POOL_2D": "AddAveragePool2D",
    "BATCH_MATMUL": "AddBatchMatMul",
    "CAST": "AddCast",
    "CONCATENATION": "AddConcatenation",
    "CONV_2D": "AddConv2D",
    "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
    "DEQUANTIZE": "AddDequantize",
    "EXP": "AddExp",
    "FULLY_CONNECTED": "AddFullyConnected",
    "GATHER": "AddGather",
    "LOGISTIC": "AddLogistic",
    "MAXIMUM": "AddMaximum",
    "MAX_POOL_2D": "AddMaxPool2D",
    "MINIMUM": "AddMinimum",
    "MUL": "AddMul",
    "PAD": "AddPad",
    "QUANTIZE": "AddQuantize",
    "REDUCE_MAX": "AddReduceMax",
    "RELU": "AddRelu",
    "RELU6": "AddRelu6",
    "RESHAPE": "AddReshape",
    "RESIZE_NEAREST_NEIGHBOR": "AddResizeNearestNeighbor",
    "SOFTMAX": "AddSoftmax",
    "STRIDED_SLICE": "AddStridedSlice",
    "SUB": "AddSub",
    "SUM": "AddSum",
    "TANH": "AddTanh",
    "TRANSPOSE": "AddTranspose",
}
FUSED_ACT = {0: None, 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH"}


def model_ops(tflite_path):
    from tensorflow.lite.python import schema_py_generated as schema
    buf = Path(tflite_path).read_bytes()
    m = schema.Model.GetRootAsModel(buf, 0)
    sg = m.Subgraphs(0)
    builtin = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if isinstance(v, int)}
    counts, fused = {}, set()
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        code = int(m.OperatorCodes(op.OpcodeIndex()).BuiltinCode())
        name = builtin.get(code, "OP_%d" % code)
        counts[name] = counts.get(name, 0) + 1
        try:
            opt = op.BuiltinOptions()
        except Exception:
            opt = None
        if opt is not None and hasattr(opt, "FusedActivationFunction"):
            fused.add(FUSED_ACT.get(int(opt.FusedActivationFunction()), None))
    fused.discard(None)
    return counts, sorted(fused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="export/out/model_int8.tflite")
    ap.add_argument("--outdir", default="export/firmware_overlay")
    ap.add_argument("--dtype", default="int8", choices=["int8", "int16"])
    ap.add_argument("--hname", default="model_config.h")
    ap.add_argument("--symbol", default="det_model", help="C array symbol in det_model.cc")
    ap.add_argument("--hfile", default="det_model.h", help="header the config includes")
    ap.add_argument("--extra-ops", default="",
                    help="comma list of ops to always register (e.g. the intent model's ops)")
    a = ap.parse_args()
    tp = Path(a.tflite) if Path(a.tflite).is_absolute() else ROOT / a.tflite
    od = Path(a.outdir) if Path(a.outdir).is_absolute() else ROOT / a.outdir
    od.mkdir(parents=True, exist_ok=True)

    counts, fused = model_ops(tp)
    ops = sorted(counts)
    missing = [o for o in ops if o not in RESOLVER]
    if missing:
        print("[FW] WARNING ops not in RESOLVER map:", missing)
    # fused activations also need their own registration in TFLM
    extra = [o.strip() for o in a.extra_ops.split(",") if o.strip()]
    for o in extra:
        if o not in RESOLVER:
            print("[FW] WARNING extra op not in RESOLVER map:", o)
    need = sorted(set(ops) | set(extra) | {f for f in fused if f in RESOLVER})
    methods = [RESOLVER[o] for o in need if o in RESOLVER]
    n_res = len(methods)

    ar = analyze(tp)
    from tensorflow.lite.python import schema_py_generated as schema
    mb = schema.Model.GetRootAsModel(tp.read_bytes(), 0)
    sg = mb.Subgraphs(0)
    ti = sg.Tensors(sg.Inputs(0))
    input_shape = [ti.Shape(j) for j in range(ti.ShapeLength())]
    input_h, input_w = int(input_shape[1]), int(input_shape[2])
    arena_kb = int(math.ceil(ar["arena_estimate_kb"] / 512.0) * 512)
    arena_kb = max(arena_kb, 512)

    lines = []
    for m_ in methods:
        lines.append("    (r).%s();" % m_)
    reg = " \\\n".join(lines)

    hdr = f"""#pragma once
/* ==========================================================================
 * model_config.h - OVERLAY cho model export 3 muc (stride 4/8/16, DFL bake san).
 * AUTO-GENERATED boi export/gen_firmware.py tu {tp.name} - KHONG sua tay.
 * Thay the file main/model_config.h cua repo baseline.
 * ==========================================================================
 * Khac baseline:
 *   - RESOLVER_SIZE {n_res} (baseline 12) va REGISTER_OPS dung danh sach op THAT cua
 *     model int8 (doc tu flatbuffer). Chi dung {n_res} op, xem REGISTER_OPS.
 *   - Them DET_INPUT_H/W, DET_LEVELS, DET_LEVEL*_H/W, DET_CHANNELS cho infer.cc moi.
 *   - DET_ARENA_KB {arena_kb}: uoc tinh theo lifetime cua tensor (peak {ar['peak_live_tensor_bytes']} B
 *     tai op #{ar['peak_at_op']} + metadata {ar['tensor_meta_bytes']} B + 10% duty) = {ar['arena_estimate_bytes']} B.
 *     Arena van cap tu PSRAM (heap_caps_aligned_alloc MALLOC_CAP_SPIRAM).
 *   - Giu nguyen phan textcnn / vocab (khong doi).
 * ==========================================================================*/
#include "{{HDR}}"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   {{SYM}}          /* mang sinh boi gen_c_array.py, xem --ccname */
#define TXT_MODEL_DATA   textcnn_model
#define VOCAB_DATA       vocab
#define VOCAB_LEN        vocab_len

/* ---- Detection model IO (int8, full-integer) -------------------------------
 * input : 1x240x320x3 int8, scale=1/255, zero_point=-128  (== pixel - 128, LUT infer.cc)
 * output: DET_LEVELS tensor NHWC 1xHxWx12, int8, per-tensor scale/zp lay tu tensor
 *   ch0    = p_obj  (xac suat)
 *   ch1..4 = cx, cy, w, h  (phan so cua anh goc 240x320)
 *   ch5..11= xac suat 7 class
 * Thu tu output trong flatbuffer KHONG theo muc: (32x40), (64x80), (16x20).
 * infer.cc doc dims tung tensor -> khong phu thuoc thu tu.
 */
#define DET_INPUT_H      {input_h}
#define DET_INPUT_W      {input_w}
#define DET_LEVELS       3
/* DET_CHANNELS (= 5 + NUM_CLASSES = 12) do logic.h dinh nghia, khong dinh nghia lai o day. */
/* muc 0: 60x80 (stride 4), muc 1: 30x40 (stride 8), muc 2: 15x20 (stride 16)
 * (240x320 chia 4); model chay tren anh da pad 8 dong tren/duoi -> 256x320 noi bo */

#define DET_ARENA_KB     {arena_kb}
/* So box ung vien toi da TRUOC NMS (decode_levels dung som khi day).
 * Do tren 120 anh val sach voi model int16: max 100 -> mAP50 0.7125; 512 -> 0.9602;
 * 1024 -> 0.9662 (conf 0.02); 2048 -> 0.9689 (conf 0.01); 4096/conf 0.005 -> 0.9709
 * (== moc eval python 0.9710). Chon 2048 (~48 KB PSRAM cho det_t 24 B) + conf 0.01:
 * mAP50 0.9689, delta -0.0039 so voi FP32, 1348 box/anh. Tang len 4096 neu can. */
#define DET_MAX_CAND     2048
#define TXT_ARENA_KB     128
/* 0.3f (baseline) -> 0.9463 mAP50; 0.01f -> 0.9689. Firmware tu loc lai theo nguong
 * rieng cua ung dung neu can, nhung KHONG nen dat cao hon 0.05f khi cham diem mAP. */
#define CONF_THRESH      0.01f
#define NMS_IOU          0.5f

/* Op that cua model (so lan xuat hien):
{chr(10).join(' *   %-26s %d' % (o, counts[o]) for o in ops)}
 * Fused activation phai dang ky them: {fused if fused else 'khong co'}
 * Doi model -> AllocateTensors loi se bao ten op thieu: them vao REGISTER_OPS
 * va tang RESOLVER_SIZE.
 */
#define RESOLVER_SIZE    {n_res}
#define REGISTER_OPS(r) do {{ \\
{reg} \\
}} while (0)
"""
    hdr = hdr.replace("{HDR}", a.hfile).replace("{SYM}", a.symbol)
    if a.dtype == "int16":
        hdr = hdr.replace("int8, full-integer", "int16 activations + int8 weights (full-integer)")
        hdr = hdr.replace("int8, scale=1/255, zero_point=-128", "int16, scale=1/32768, zero_point=0")
    (od / a.hname).write_text(hdr, encoding="utf-8")

    dh = ("#pragma once\n"
          "/* AUTO-GENERATED - mang byte cua model_int8.tflite (xem det_model.cc). */\n"
          "extern const unsigned char det_model[];\n"
          "extern const unsigned int det_model_len;\n")
    (od / "det_model.h").write_text(dh, encoding="utf-8")
    (od / "model_ops.txt").write_text(
        "\n".join("%-28s %d" % (o, counts[o]) for o in ops) + "\n", encoding="utf-8")

    info = dict(resolver_size=n_res, ops=ops, op_counts=counts, fused_activations=fused,
                missing_from_map=missing, arena=ar, arena_kb=arena_kb,
                tflite=str(tp), tflite_bytes=tp.stat().st_size)
    (od / "firmware_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[FW] model_config.h: RESOLVER_SIZE=%d, DET_ARENA_KB=%d, ops=%d" %
          (n_res, arena_kb, len(ops)))
    print("[FW] ops:", ", ".join(ops))
    if fused:
        print("[FW] fused activations:", fused)
    print("[FW] arena estimate:", ar)


if __name__ == "__main__":
    main()