#!/usr/bin/env bash
# Export checkpoint -> ONNX (RAW-DPL) -> TFLite INT8 -> mang C (.cc) cho firmware.
# RAW-DPL: do thi dung o xac suat lop + 4x16 DFL logits; phan giai ma DFL chay
# tren MCU (firmware/main/logic.c: decode_raw) => bo duoc TRANSPOSE/SOFTMAX tren
# device (~800 ms) va do chinh xac box int8 gan bang FP32.
#   bash 02_training/quantize/export_int8.sh <ckpt.pt> <tag>
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
CKPT="${1:-$PKG/02_training/models/qat_da4.pt}"
TAG="${2:-da4}"
MAIN_PY="${MAIN_PY:-python}"             # venv torch (xpu)
TF_PY="${TF_PY:-python}"                 # venv tensorflow (onnx2tf)
OUT="$PKG/02_training/_work/exp_$TAG"
CALIB="${CALIB:-$PKG/02_training/quantize/calib/calib_250.npy}"
INPUT_SHAPE="${INPUT_SHAPE:-1,240,320,3}"
SIM_SHAPE="${SIM_SHAPE:-1,3,240,320}"
export PYTHONPATH="$PKG/02_training/detect:$PKG/02_training/quantize:${PYTHONPATH:-}"
export PYTHONIOENCODING=utf-8
export MPLCONFIGDIR="$PKG/02_training/work/mpl"
export YOLO_CONFIG_DIR="$PKG/02_training/work/ultralytics"
mkdir -p "$OUT" "$PKG/02_training/_work/o2t_$TAG" "$PKG/02_training/models"
[ -f "$CALIB" ] || { echo "Thieu $CALIB - hay chay make_calib.sh truoc"; exit 1; }

echo "== [A] $CKPT -> onnx (raw-DPL) =="
"$MAIN_PY" "$PKG/02_training/quantize/export_onnx.py" --weights "$CKPT" --outdir "$OUT" --raw-dfl 1

echo "== [A3] onnxsim =="
"$TF_PY" "$PKG/02_training/quantize/simplify_onnx.py" --in "$OUT/model.onnx" --out "$OUT/model_sim.onnx" --shape "$SIM_SHAPE"

echo "== [B1] onnx2tf =="
"$TF_PY" -m onnx2tf -i "$(cygpath -m "$OUT/model_sim.onnx" 2>/dev/null || echo "$OUT/model_sim.onnx")" \
  -o "$(cygpath -m "$PKG/02_training/_work/o2t_$TAG" 2>/dev/null || echo "$PKG/02_training/_work/o2t_$TAG")" \
  -b 1 -ois "$INPUT_SHAPE" -tb tf_converter -osd -coion > "$OUT/onnx2tf.log" 2>&1 \
  || { echo "onnx2tf FAILED"; tail -30 "$OUT/onnx2tf.log"; exit 1; }

echo "== [B2] full int8 =="
"$TF_PY" "$PKG/02_training/quantize/convert_tflite.py" \
  --savedmodel "$PKG/02_training/_work/o2t_$TAG" --calib "$CALIB" \
  --out "$PKG/02_training/models/model_int8_$TAG.tflite" \
  --float_out "$PKG/02_training/models/model_float32_$TAG.tflite"

echo "== [B4] mang C + config firmware =="
"$TF_PY" "$PKG/02_training/quantize/gen_c_array.py" \
  --tflite "$PKG/02_training/models/model_int8_$TAG.tflite" --outdir "$OUT" \
  --also "" --symbol det_model --hname det_model.h --ccname det_model.cc
"$TF_PY" "$PKG/02_training/quantize/gen_firmware.py" \
  --tflite "$PKG/02_training/models/model_int8_$TAG.tflite" --outdir "$OUT" --dtype int8 \
  --extra-ops GATHER,FULLY_CONNECTED,MAX_POOL_2D,RESHAPE,SOFTMAX

ls -l "$PKG/02_training/models/model_int8_$TAG.tflite"
echo "== DONE $TAG -> tiep: bash 02_training/quantize/install_to_firmware.sh $TAG =="
