#!/usr/bin/env bash
# Evaluate q_p2d checkpoints and search a model soup, then log everything.
set -u
cd F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI || exit 1
export PYTHONPATH=F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/pysandbox
export MPLCONFIGDIR=work/mpl
export YOLO_CONFIG_DIR=work/ultralytics
P=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
R=work/runs/q_p2d/weights
LOG=work/logs/eval_q2d.log
: > "$LOG"

CAND="models/p2s_a.pt models/q_p2a_best.pt models/q_p2a_last.pt"
for e in 130 150 170 190 210 230; do
  [ -f "$R/epoch$e.pt" ] && CAND="$CAND $R/epoch$e.pt"
done
for f in "$R/best.pt" "$R/last.pt"; do [ -f "$f" ] && CAND="$CAND $f"; done
PP=""
for f in F:/tele/edge-ai-challenge-2026-lan-2/work/runs/q_p2b/weights/last.pt; do [ -f "$f" ] && PP="$PP $f"; done
CAND="$CAND$PP"

echo "=== eval singles ===" | tee -a "$LOG"
$P work/eval_many.py --weights $CAND --conf 0.0005 --iou 0.65 --halves 1 2>&1 | grep -vE "WARNING|warn" | tee -a "$LOG"

echo "=== soup search ===" | tee -a "$LOG"
$P work/soup_search.py $CAND --conf 0.0005 --iou 0.65 --out work/soups/soup_v11.pt 2>&1 \
  | grep -vE "WARNING|warn" | tee -a "$LOG"
echo "PIPELINE_DONE" | tee -a "$LOG"
