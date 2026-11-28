#!/usr/bin/env bash
# Export a ReLU6-trained liteC detector to FULL INT8 TFLite (no SiLU clamps needed:
# activations are already bounded to [0, 6] by construction).
#   bash export/relu6/export_int8_relu6.sh [checkpoint] [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
CKPT="${1:-work/runs/q_relu6/relu6a/weights/best.pt}"
TAG="${2:-relu6}"
MAIN_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
TF_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe
OUT="export/relu6/_exp_$TAG"

export PYTHONPATH="$ROOT/work/pysandbox"
export MPLCONFIGDIR="$ROOT/work/mpl"
export YOLO_CONFIG_DIR="$ROOT/work/ultralytics"
export LAN2_DATA=F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers

mkdir -p "$OUT" "export/relu6/out" "export/relu6/_tmp"
echo "== [A] $CKPT -> onnx (ReLU6, dfl2d) =="
"$MAIN_PY" export/export_onnx.py --weights "$CKPT" --outdir "$OUT" --dfl2d 1

echo "== [A4] FP32 mAP of checkpoint (120 val, CPU) =="
"$MAIN_PY" export/eval_fp32.py --weights "$CKPT" --limit 120 --outdir "$OUT" --device cpu

echo "== [A3] onnxsim =="
"$TF_PY" export/simplify_onnx.py --in "$OUT/model.onnx" --out "$OUT/model_sim.onnx"

echo "== [B1] onnx2tf =="
rm -rf "export/relu6/_tmp/o2t_$TAG"
"$TF_PY" -m onnx2tf -i "$(cygpath -m "$ROOT/$OUT/model_sim.onnx")" \
    -o "$(cygpath -m "$ROOT/export/relu6/_tmp/o2t_$TAG")" -b 1 -ois 1,240,320,3 \
    -tb tf_converter -osd -coion > "$OUT/onnx2tf.log" 2>&1 \
    || { echo "onnx2tf FAILED"; tail -30 "$OUT/onnx2tf.log"; exit 1; }

echo "== [B2] full int8 =="
"$TF_PY" export/convert_tflite.py \
    --savedmodel "$(cygpath -m "$ROOT/export/relu6/_tmp/o2t_$TAG")" \
    --calib "$(cygpath -m "$ROOT/export/out/calib_250.npy")" \
    --out "$(cygpath -m "$ROOT/export/relu6/out/model_int8_$TAG.tflite")" \
    --float_out "$(cygpath -m "$ROOT/export/relu6/out/model_float32_$TAG.tflite")" \
    --meta_out "$(cygpath -m "$ROOT/export/relu6/out/tflite_io_meta_$TAG.json")"

echo "== [B3] verify int8 vs FP32 =="
"$TF_PY" export/eval_tflite.py \
    --tflite "$(cygpath -m "$ROOT/export/relu6/out/model_int8_$TAG.tflite")" \
    --onnx "$(cygpath -m "$ROOT/$OUT/model_sim.onnx")" \
    --limit 120 --outdir "$(cygpath -m "$ROOT/$OUT")"

echo "== [B4] C array + firmware config (int8) =="
"$TF_PY" export/gen_c_array.py --tflite "export/relu6/out/model_int8_$TAG.tflite" \
    --outdir "$OUT" --also "" --symbol det_model --hname det_model.h --ccname det_model.cc
"$TF_PY" export/gen_firmware.py --tflite "export/relu6/out/model_int8_$TAG.tflite" \
    --outdir "$OUT" --dtype int8 \
    --extra-ops GATHER,FULLY_CONNECTED,MAX_POOL_2D,RESHAPE,SOFTMAX

echo "== DONE $TAG =="
ls -l "export/relu6/out/model_int8_$TAG.tflite"
