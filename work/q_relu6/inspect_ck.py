# -*- coding: utf-8 -*-
"""Inspect the slim q_v20e checkpoint: wrapper type, params, SiLU count, hooks."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(ROOT / "solution/lib"))
sys.path.insert(0, str(ROOT / "work"))
import lite_head  # noqa: F401
lite_head.register()

CK = ROOT / "submission_v22/models/detect_q_v20e_best.pt"
obj = torch.load(str(CK), map_location="cpu", weights_only=False)
print("top type:", type(obj))
if isinstance(obj, dict):
    print("keys:", list(obj.keys()))
    m = obj.get("model", obj)
else:
    m = obj
print("model type:", type(m))
inner = getattr(m, "model", m)
print("inner type:", type(inner), "len:", len(inner) if hasattr(inner, "__len__") else "-")
params = sum(p.numel() for p in inner.parameters()) if hasattr(inner, "parameters") else -1
print("params:", params)
print("head:", type(inner[-1]).__name__ if hasattr(inner, "__getitem__") else "-")
silu = sum(1 for x in inner.modules() if isinstance(x, nn.SiLU))
relu6 = sum(1 for x in inner.modules() if isinstance(x, nn.ReLU6))
print("SiLU:", silu, "ReLU6:", relu6)
hooks = [(n, len(mod._forward_hooks)) for n, mod in inner.named_modules() if getattr(mod, "_forward_hooks", None)]
hooks = [h for h in hooks if h[1]]
print("modules with forward hooks:", len(hooks), hooks[:5])
args = getattr(inner, "args", None)
print("args imgsz:", args.get("imgsz") if isinstance(args, dict) else getattr(args, "imgsz", None))
print("yaml file:", getattr(inner, "yaml_file", None))
