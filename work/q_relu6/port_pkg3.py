# -*- coding: utf-8 -*-
from pathlib import Path
PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
Q = PKG / "02_training/quantize"

def sub(path, pairs):
    f = Path(path); s = f.read_text(encoding="utf-8")
    for a, b in pairs:
        if a in s:
            s = s.replace(a, b); print("  hit", a[:50])
        else:
            print("  MISS", a[:50])
    f.write_text(s, encoding="utf-8")

sub(Q / "tflite_common.py", [
    ('QUAL = Path(os.environ.get("LAN2_DATA") or r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers")',
     'QUAL = Path(os.environ.get("PKG_ROOT") or ROOT) / "01_dataset"'),
    ('VAL_CLEAN = SOL / "data" / "val_clean.txt"', 'VAL_CLEAN = ROOT / "01_dataset/val_vc/val_clean.txt"'),
])

sub(Q / "export_onnx.py", [
    ('clean = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers/QUALIFIER_SOLUTION/data/val_clean.txt")',
     'clean = Path(__file__).resolve().parents[2] / "01_dataset/val_vc/val_clean.txt"'),
    ('img_dir = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/images/val")',
     'img_dir = Path(__file__).resolve().parents[2] / "01_dataset/val_vc/images"'),
])
print("done")
