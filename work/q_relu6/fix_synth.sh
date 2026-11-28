cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/fix_synth.py <<'PYEOF'
from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")

f = P / "02_training/detect/synth2.py"
s = f.read_text(encoding="utf-8")
old = '    # Bo nop chi kem phan negative cua tap web (khong kem anh Commons da tai ve)\n    bgs += sorted'
assert old in s, s[:1500]
s = s.replace(old, '    # Bo nop chi kem phan negative cua tap web (khong kem anh Commons da tai ve)\n    bgs = sorted', 1)
f.write_text(s, encoding="utf-8")

f = P / "02_training/detect/synth3.py"
s = f.read_text(encoding="utf-8")
head_old = """import os
import sys, random
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pathlib import Path
"""
head_new = """import os
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
"""
assert head_old in s, s[:600]
s = s.replace(head_old, head_new, 1)
f.write_text(s, encoding="utf-8")
print("fixed")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/fix_synth.py
cd FINAL_SUBMISSION
PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
$PY 02_training/detect/synth2.py --train 5 --val 5 2>&1 | tail -3
sed -e 's/("train", 4000, bgs\[nv:\]), ("val", 400, bgs\[:nv\])/("train", 3, bgs[nv:]), ("val", 2, bgs[:nv])/' -e 's/OUT = ROOT \/ "02_training\/_work\/synth3"/OUT = ROOT \/ "02_training\/_work\/synth3smoke"/' 02_training/detect/synth3.py > 02_training/detect/_smoke_synth3.py
$PY 02_training/detect/_smoke_synth3.py 2>&1 | tail -5
rm -f 02_training/detect/_smoke_synth3.py
echo "--- synth2:"; ls 02_training/_work/synth2/320x240/images/train | head -3
echo "--- synth3:"; ls 02_training/_work/synth3smoke/320x240/images/train 2>/dev/null | head -3
