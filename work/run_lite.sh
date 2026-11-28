#!/bin/bash
# Launch the full lite-head (capacity-rebalanced) run with level-aligned KD.
set -u
cd F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI || exit 1
export PYTHONPATH=work/pysandbox
export MPLCONFIGDIR=work/mpl
export YOLO_CONFIG_DIR=work/ultralytics
export MODEL=${MODEL:-work/init_liteA.pt}
export TEACHER=models/teacher_q_m320_best.pt
export OFFSET=1 DIS=2.0 DISCLS=0.5 LITE=1 BOX=24 CLS=48
export EPOCHS=${EPOCHS:-280} NAME=${NAME:-q_liteA} WORKERS=6 DET=0
export OPT=${OPT:-MuSGD} LR=${LR:-0.01} SEED=${SEED:-2024} SAVE_PERIOD=${SAVE_PERIOD:-20}
export FRACTION=1.0
PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
"$PY" work/train_kd.py > "work/logs/${NAME}.log" 2>&1
echo "EXIT=$?"
