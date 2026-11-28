#!/usr/bin/env bash
# Export the QAT detector in RAW-DPL form: the TFLite graph stops at class
# probabilities + raw 4x16 DFL logits; the DFL softmax/expectation decode runs
# on the MCU in float (firmware/main/logic.c: decode_raw). Removes the big
# TRANSPOSE/SOFTMAX decode ops from the graph (~800 ms on device) and makes the
# int8 box precision almost equal to FP32.
#   bash export/relu6/export_int8_raw.sh [checkpoint] [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
CKPT="${1:-export/relu6/qat_e40.pt}"
TAG="${2:-rawq}"
MAIN_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
TF_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe
OUT="export/relu6/_exp_$TAG"
INPUT_SHAPE="${INPUT_SHAPE:-1,240,320,3}"
SIM_SHAPE="${SIM_SHAPE:-1,3,240,320}"

export PYTHONPATH="$ROOT/work/pysandbox"
export MPLCONFIGDIR="$ROOT/work/mpl"
export YOLO_CONFIG_DIR="$ROOT/work/ultralytics"
export LAN2_DATA=F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers

mkdir -p "$OUT" "export/relu6/out" "export/relu6/_tmp"
echo "== [A] $CKPT -> onnx (raw-DPL, 6 outputs) =="
"$MAIN_PY" export/export_onnx.py --weights "$CKPT" --outdir "$OUT" --raw-dfl 1 ${EXTRA:-}

echo "== [A3] onnxsim =="
"$TF_PY" export/simplify_onnx.py --in "$OUT/model.onnx" --out "$OUT/model_sim.onnx" --shape "$SIM_SHAPE"

echo "== [B1] onnx2tf =="
rm -rf "export/relu6/_tmp/o2t_$TAG"
"$TF_PY" -m onnx2tf -i "$(cygpath -m "$ROOT/$OUT/model_sim.onnx")" \
    -o "$(cygpath -m "$ROOT/export/relu6/_tmp/o2t_$TAG")" -b 1 -ois "$INPUT_SHAPE" \
    -tb tf_converter -osd -coion > "$OUT/onnx2tf.log" 2>&1 \
    || { echo "onnx2tf FAILED"; tail -30 "$OUT/onnx2tf.log"; exit 1; }

echo "== [B2] full int8 =="
"$TF_PY" export/convert_tflite.py \
    --savedmodel "$(cygpath -m "$ROOT/export/relu6/_tmp/o2t_$TAG")" \
    --calib "$(cygpath -m "${CALIB:-$ROOT/export/out/calib_250.npy}")" \
    --out "$(cygpath -m "$ROOT/export/relu6/out/model_int8_$TAG.tflite")" \
    --float_out "$(cygpath -m "$ROOT/export/relu6/out/model_float32_$TAG.tflite")" \
    --meta_out "$(cygpath -m "$ROOT/export/relu6/out/tflite_io_meta_$TAG.json")"

echo "== [B4] C array + firmware config =="
"$TF_PY" export/gen_c_array.py --tflite "export/relu6/out/model_int8_$TAG.tflite" \
    --outdir "$OUT" --also "" --symbol det_model --hname det_model.h --ccname det_model.cc
"$TF_PY" export/gen_firmware.py --tflite "export/relu6/out/model_int8_$TAG.tflite" \
    --outdir "$OUT" --dtype int8 \
    --extra-ops GATHER,FULLY_CONNECTED,MAX_POOL_2D,RESHAPE,SOFTMAX

echo "== DONE $TAG =="
ls -l "export/relu6/out/model_int8_$TAG.tflite" "export/relu6/out/model_float32_$TAG.tflite"
echo "next: bash work/q_relu6/integrate_fw_raw.sh $TAG"
