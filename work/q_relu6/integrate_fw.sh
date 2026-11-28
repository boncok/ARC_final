#!/usr/bin/env bash
# Integrate a freshly exported int8 detector into the firmware overlay.
# Backs up the current model files first; patches live thresholds and TXT arena.
# WARNING: this installs a BAKED (3-output) model. The current firmware runs the
# raw-DPL model (6 outputs) -> use work/q_relu6/integrate_fw_raw.sh instead.
#   bash work/q_relu6/integrate_fw.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
TAG="${1:-relu6}"
EXP="export/relu6/_exp_$TAG"
DST="firmware/baseline/main"
BK="work/q_relu6/fw_backup_$TAG"

for f in "$EXP/det_model.cc" "$EXP/det_model.h" "$EXP/model_config.h"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done

mkdir -p "$BK"
cp "$DST/models/det_model.cc" "$DST/models/det_model.h" "$DST/model_config.h" "$BK/"
cp "$EXP/det_model.cc" "$EXP/det_model.h" "$DST/models/"
cp "$EXP/model_config.h" "$DST/model_config.h"

sed -i 's|^#define CONF_THRESH .*|#define CONF_THRESH      0.20f|' "$DST/model_config.h"
sed -i 's/^#define NMS_IOU .*/#define NMS_IOU          0.50f/' "$DST/model_config.h"
sed -i 's/^#define TXT_ARENA_KB .*/#define TXT_ARENA_KB     256/' "$DST/model_config.h"

echo "[integrate] tag=$TAG backup=$BK"
grep -E "DET_ARENA_KB|CONF_THRESH|NMS_IOU|TXT_ARENA_KB|RESOLVER_SIZE" "$DST/model_config.h"
grep -E "AddRelu6|AddMinimum|AddMaximum" "$DST/model_config.h" || true
