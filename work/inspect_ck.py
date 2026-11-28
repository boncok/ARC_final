# -*- coding: utf-8 -*-
import torch, json
from pathlib import Path
for f in ["models/soup_kd3_c_FINAL.pt", "models/q_kd3_best.pt"]:
    p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI") / f
    ck = torch.load(p, map_location="cpu", weights_only=False)
    net = ck.get("ema") or ck.get("model")
    sd = net.state_dict() if hasattr(net, "state_dict") else net
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    try:
        m = net.model if hasattr(net, "model") else net
        y = getattr(m, "yaml", None)
        print(f, "params", f"{n:,}", "yaml_path", (y or {}).get("yaml_file"), "depth", (y or {}).get("depth"), "stride", getattr(m, "stride", None), flush=True)
        print("  names", getattr(m, "names", None), flush=True)
        args = None
        if isinstance(ck, dict):
            args = ck.get("train_args") or (ck.get("model").args.__dict__ if hasattr(ck.get("model"), "args") else None)
        if args:
            ks = ["data","imgsz","epochs","batch","model","optimizer","lr0","seed","deterministic","degrees","scale","mosaic","mixup","close_mosaic","erasing","translate"]
            print("  args", {k: args.get(k) for k in ks if k in args}, flush=True)
    except Exception as e:
        print("  inspect err", e, flush=True)
