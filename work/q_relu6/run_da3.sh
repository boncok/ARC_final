#!/usr/bin/env bash
set -euo pipefail
cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
export PYTHONIOENCODING=utf-8
PY="F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe"
$PY work/q_relu6/prep_da2_cache.py 2>&1 | tail -2
export MODEL=export/relu6/qat_da2.pt NAME=q_da3 DATA=work/ds_mixed/data_da2.yaml EPOCHS=8 LR0=0.002
export BATCH=48 IMGSZ=320 SEED=778 DIS=2.0 DISCLS=2.0 DISP2=0.5
export OUT=export/relu6/qat_da3.pt
$PY work/q_relu6/run_da2_wrap.py > work/logs/q_da3.log 2>&1
