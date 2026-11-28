from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/relu6/eval_real.py")
s = p.read_text(encoding="utf-8")
if '"synth3"' not in s:
    s = s.replace('''    "synth2": dict(''', '''    "synth3": dict(img=ROOT / "work/synth3/320x240/images/val", lab=ROOT / "work/synth3/320x240/labels/val",
                   ext=".jpg", names=None),
    "synth2": dict(''', 1)
    p.write_text(s, encoding="utf-8")
print("ok")
