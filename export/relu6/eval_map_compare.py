# -*- coding: utf-8 -*-
"""Relative mAP check baked vs raw on the val_clean names (now inside train/)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "export")); sys.path.insert(0, str(ROOT / "export/relu6")); sys.path.insert(0, str(ROOT / "solution/lib"))
import tflite_common as C
import compare_int8_fp32 as H

H.IMGDIR = Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/images")
names = [n[:-4] for n in C.eval_names(120)]
gt, M = C.load_gt([n + ".png" for n in names])
gt = {k: v for k, v in gt.items()}
for tag, path in [("int8_baked", "export/relu6/out/model_int8_qat_e40.tflite"),
                  ("int8_raw", "export/relu6/out/model_int8_rawq.tflite"),
                  ("fp32_raw", "export/relu6/out/model_float32_rawq.tflite")]:
    r = H.run(ROOT / path, names)
    pred = {}
    for n in names:
        b, s, c = r[n]
        pred[n + ".png"] = {"boxes": b * np.array([320, 240, 320, 240]), "scores": s, "cls": c}
    m50, m5095, _ = M.evaluate(pred, gt, f"[{tag}]")
    print(f"{tag}: mAP50={m50:.4f} mAP50-95={m5095:.4f}")
