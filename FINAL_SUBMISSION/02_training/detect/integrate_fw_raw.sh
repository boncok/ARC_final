#!/usr/bin/env bash
# Install the RAW-DPL int8 detector (_exp_rawq) into the firmware overlay and
# back up everything the raw pipeline changed (model files, config, logic/infer).
# Use export/relu6/export_int8_raw.sh to (re)produce _exp_rawq first.
#   bash work/q_relu6/integrate_fw_raw.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
TAG="${1:-rawq}"
EXP="export/relu6/_exp_$TAG"
DST="firmware/baseline/main"
BK="work/q_relu6/fw_backup_$TAG"
TF_PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe

for f in "$EXP/det_model.cc" "$EXP/det_model.h"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
if [ ! -f "$EXP/model_config.h" ]; then
    echo "[integrate] generating $EXP/model_config.h"
    "$TF_PY" export/gen_firmware.py --tflite "export/relu6/out/model_int8_$TAG.tflite" \
        --outdir "$EXP" --dtype int8 \
        --extra-ops GATHER,FULLY_CONNECTED,MAX_POOL_2D,RESHAPE,SOFTMAX
fi

mkdir -p "$BK"
cp "$DST/models/det_model.cc" "$DST/models/det_model.h" "$DST/model_config.h" \
   "$DST/logic.c" "$DST/logic.h" "$DST/infer.cc" "$DST/main.c" "$BK/"
cp "$EXP/det_model.cc" "$EXP/det_model.h" "$DST/models/"
cp "$EXP/model_config.h" "$DST/model_config.h"

# raw decode lives in firmware float code -> keep the tuned runtime constants
sed -i 's|^#define CONF_THRESH .*|#define CONF_THRESH      0.20f|' "$DST/model_config.h"
sed -i 's/^#define NMS_IOU .*/#define NMS_IOU          0.50f/' "$DST/model_config.h"
sed -i 's/^#define TXT_ARENA_KB .*/#define TXT_ARENA_KB     256/' "$DST/model_config.h"

echo "[integrate] tag=$TAG backup=$BK"
grep -E "DET_ARENA_KB|CONF_THRESH|NMS_IOU|TXT_ARENA_KB|RESOLVER_SIZE" "$DST/model_config.h"
echo "rebuild: cmake --build build (or idf.py build) then flash"
