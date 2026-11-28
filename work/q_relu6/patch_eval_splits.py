import re
from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/relu6/eval_real.py")
s = p.read_text(encoding="utf-8")
if '"synth2"' not in s:
    s = s.replace('''    "synth384": dict(''', '''    "synth2": dict(img=ROOT / "work/synth2/320x240/images/val", lab=ROOT / "work/synth2/320x240/labels/val",
                   ext=".jpg", names=None),
    "web9": dict(img=ROOT / "work/web9/images/val", lab=ROOT / "work/web9/labels/val",
                 ext=".jpg", names=None),
    "synth384": dict(''', 1)
    p.write_text(s, encoding="utf-8")
    print("patched")
else:
    print("already")
