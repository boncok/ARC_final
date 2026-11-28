#!/usr/bin/env bash
# Tao calib_250.npy cho luong tu hoa int8 (250 anh in-domain, seed 0).
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python}"
mkdir -p "$PKG/02_training/quantize/calib"
"$PY" "$PKG/02_training/quantize/make_calib.py" \
  --imgs "$PKG/01_dataset/ds_local/images" \
  --n 250 --seed 0 \
  --out "$PKG/02_training/quantize/calib/calib_250.npy"
echo "== DONE: 02_training/quantize/calib/calib_250.npy =="
