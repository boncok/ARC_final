cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
rm -rf 02_training/_work/synth2 02_training/_work/synth3smoke
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
python - <<'PY'
from pathlib import Path
p = Path("00_docs/02_TAI_LAP_END_TO_END.md")
s = p.read_text(encoding="utf-8")
old = "$PY 02_training/detect/synth2.py\n"
new = "$PY 02_training/detect/synth2.py --train 3000 --val 0   # bản nộp dùng đúng như vậy (3.000 ảnh)\n"
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("doc note ok")
PY
bash ../work/q_relu6/mksums.sh | tail -2
