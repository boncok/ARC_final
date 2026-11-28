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
