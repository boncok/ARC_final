from pathlib import Path
PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = PKG / "02_training/quantize/export_onnx.py"
s = f.read_text(encoding="utf-8")
s = s.replace('import os\n', 'import os\nROOT = Path(__file__).resolve().parents[2]\n', 1)
f.write_text(s, encoding="utf-8")
print("ok")
