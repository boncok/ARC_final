# -*- coding: utf-8 -*-
"""Convert the slim q_v20e detector to ReLU6 activations (same weights).

Every ultralytics Conv shares Conv.default_act (one SiLU instance), so the swap
must be done per Conv. ReLU6 bounds activations to [0, 6], which is what makes
per-tensor int8 activation quantisation feasible on the ESP32-S3.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "work"))
import lite_head  # noqa: F401
lite_head.register()
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv

SRC = ROOT / "submission_v22/models/detect_q_v20e_best.pt"
DST = ROOT / "work/q_relu6/relu6_init.pt"


def main():
    m = YOLO(str(SRC)).model
    relu = nn.ReLU6(inplace=True)
    n = [0]

    def walk(module):
        for name, child in module.named_children():
            if isinstance(child, nn.SiLU):
                setattr(module, name, relu)
                n[0] += 1
            else:
                walk(child)

    walk(m)
    # sanity: every Conv must now use ReLU6
    left = sum(1 for mod in m.modules() if isinstance(mod, Conv) and isinstance(mod.act, nn.SiLU))
    print(f"[relu6] replaced {n[0]} SiLU -> ReLU6; Conv still SiLU: {left}")
    assert n[0] > 0 and left == 0

    DST.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m, "train_args": {}, "date": None, "epoch": -1,
                "best_fitness": None, "train_metrics": {}}, str(DST))
    print(f"[relu6] wrote {DST} ({DST.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
