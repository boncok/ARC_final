#!/usr/bin/env bash
# Huan luyen detector (QAT + Knowledge Distillation) - 1 giai doan.
# Vi du:
#   MODEL=02_training/detect/relu6_init.pt DATA=01_dataset/data_ds_local.yaml \
#   EPOCHS=120 LR0=0.006 SEED=2024 NAME=qatsup OUT=02_training/models/qat_sup.pt \
#   bash 02_training/detect/train_detect.sh
set -euo pipefail
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
export PKG_ROOT="$PKG"
PY="${PY:-python}"                       # python cua venv torch (xpu)
export PYTHONIOENCODING=utf-8

export MODEL="${MODEL:-$PKG/02_training/detect/relu6_init.pt}"
export TEACHER="${TEACHER:-$PKG/02_training/models/teacher_q_m320_best.pt}"
export DATA="${DATA:-$PKG/01_dataset/data_ds_local.yaml}"
export OUT="${OUT:-$PKG/02_training/models/qat_stage.pt}"
export NAME="${NAME:-qat_stage}"
export EPOCHS="${EPOCHS:-120}" LR0="${LR0:-0.006}" BATCH="${BATCH:-48}"
export IMGSZ="${IMGSZ:-320}" SEED="${SEED:-2024}"
export DIS="${DIS:-2.0}" DISCLS="${DISCLS:-2.0}" DISP2="${DISP2:-0.5}"

WORK="$PKG/02_training/work"; mkdir -p "$WORK"

# 1) Dung cache nhan truoc. Tren Windows, cache_labels dung ThreadPool ->
#    hay loi "PermissionError: [WinError 5]" khi chay trong sandbox chat;
#    script nay dung cung FakePool (ThreadPoolExecutor) nen chay duoc.
echo "== [1/2] label cache =="
"$PY" "$PKG/02_training/detect/prep_da2_cache.py"

# 2) Train (goi qua wrapper thay ultralytics ThreadPool -> ThreadPoolExecutor)
echo "== [2/2] train NAME=$NAME EPOCHS=$EPOCHS LR0=$LR0 =="
"$PY" "$PKG/02_training/detect/run_da2_wrap.py" 2>&1 | tee "$WORK/train_$NAME.log"

echo "== DONE: $OUT =="
