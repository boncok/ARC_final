#!/usr/bin/env bash
set -euo pipefail
cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
export PYTHONIOENCODING=utf-8
export WORKERS=6
PY="F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe"
export MODEL=export/relu6/qat_sup.pt NAME=q_da2 DATA=work/ds_mixed/data_da2.yaml EPOCHS=12 LR0=0.004
export BATCH=48 IMGSZ=320 SEED=777 DIS=2.0 DISCLS=2.0 DISP2=0.5
export OUT=export/relu6/qat_da2.pt
$PY work/q_relu6/run_da2_wrap.py > work/logs/q_da2.log 2>&1
