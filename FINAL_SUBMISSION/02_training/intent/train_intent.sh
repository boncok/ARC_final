#!/usr/bin/env bash
# Huan luyen + luong tu hoa Intent (TextCNN) -> .tflite + .cc
# Dung: PY=<tf venv python> bash 02_training/intent/train_intent.sh
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
export PKG_ROOT="$PKG"
PY="${PY:-python}"                       # python cua venv tensorflow
export PYTHONIOENCODING=utf-8
cd "$PKG"
"$PY" 02_training/intent/train_export_intent.py 2>&1 | tee "$PKG/02_training/work/train_intent.log"
echo "== DONE: 02_training/intent/{textcnn_int8.tflite,textcnn_model.cc,textcnn_model.h} =="
