# -*- coding: utf-8 -*-
"""Second-pass patches: quantize defaults + eval splits, packaged layout."""
from pathlib import Path

PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
Q = PKG / "02_training/quantize"


def sub(path, pairs, must=True):
    f = Path(path)
    s = f.read_text(encoding="utf-8")
    for a, b in pairs:
        if a not in s:
            if must:
                raise SystemExit(f"NOT FOUND in {f.name}: {a[:70]}")
            continue
        s = s.replace(a, b)
    f.write_text(s, encoding="utf-8")
    print("ok", f.relative_to(PKG).as_posix())


# --- convert_tflite.py: ROOT-based argparse defaults -------------------------
sub(Q / "convert_tflite.py", [
    ('ap.add_argument("--savedmodel", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/_tmp/o2t_sim")',
     'ap.add_argument("--savedmodel", default=str(_ROOT / "02_training/_tmp/o2t"))'),
    ('ap.add_argument("--calib", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/out/calib_250.npy")',
     'ap.add_argument("--calib", default=str(_ROOT / "02_training/quantize/calib/calib_250.npy"))'),
    ('ap.add_argument("--out", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/out/model_int8.tflite")',
     'ap.add_argument("--out", default=str(_ROOT / "02_training/models/model_int8.tflite"))'),
    ('ap.add_argument("--float_out", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/out/model_float32.tflite")',
     'ap.add_argument("--float_out", default=str(_ROOT / "02_training/models/model_float32.tflite"))'),
    ('import argparse', 'import argparse\nfrom pathlib import Path as _P\n_ROOT = _P(__file__).resolve().parents[2]'),
])

# --- make_calib.py ---------------------------------------------------------
sub(Q / "make_calib.py", [
    ('ap.add_argument("--imgs", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/ds_local/images/train")',
     'ap.add_argument("--imgs", default=str(_ROOT / "01_dataset/ds_local/images"))'),
    ('ap.add_argument("--out", default=r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/export/out/calib_250.npy")',
     'ap.add_argument("--out", default=str(_ROOT / "02_training/quantize/calib/calib_250.npy"))'),
    ('import argparse, os, sys', 'import argparse, os, sys\nfrom pathlib import Path as _P\n_ROOT = _P(__file__).resolve().parents[2]'),
])

# --- tflite_common.py ------------------------------------------------------
sub(Q / "tflite_common.py", [
    ('QUAL = Path(os.environ.get("LAN2_DATA") or r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers")',
     'QUAL = Path(os.environ.get("PKG_ROOT") or ROOT) / "01_dataset"'),
    ('VAL_CLEAN = SOL / "data" / "val_clean.txt"', 'VAL_CLEAN = ROOT / "01_dataset/val_vc/val_clean.txt"'),
    ('IMG_DIR = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/images/val")',
     'IMG_DIR = ROOT / "01_dataset/val_vc/images"'),
    ('LAB_DIR = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/labels/val")',
     'LAB_DIR = ROOT / "01_dataset/val_vc/labels"'),
])

# --- export_onnx.py --------------------------------------------------------
sub(Q / "export_onnx.py", [
    ('clean = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/egde-ai-challenge-2026-lan-2-qualifiers/QUALIFIER_SOLUTION/data/val_clean.txt")',
     'clean = _ROOT / "01_dataset/val_vc/val_clean.txt"'),
    ('img_dir = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/images/val")',
     'img_dir = _ROOT / "01_dataset/val_vc/images"'),
], must=True)
