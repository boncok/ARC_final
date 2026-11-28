from pathlib import Path
PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = PKG / "02_training/quantize/tflite_common.py"
s = f.read_text(encoding="utf-8")
old = '''SOL = QUAL / "QUALIFIER_SOLUTION"
if not (SOL / "scripts" / "04_eval_q.py").exists():
    SOL = ROOT / "solution"'''
new = '''SOL = ROOT / "02_training/quantize/eval_official"'''
assert old in s
s = s.replace(old, s and new)
f.write_text(s, encoding="utf-8")
print("tflite_common SOL ->", new)
