# -*- coding: utf-8 -*-
import torch
from pathlib import Path
R = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
for p in [R/"FINAL_VONG_LOAI/models/soup_kd3_c_FINAL.pt", R/"FINAL_VONG_LOAI/models/q_kd3_best.pt", R/"qual_work/q_p2a_best.pt", R/"qual_work/p2/kd6_p2_hp32_init.pt", R/"qual_work/p2s_a.pt"]:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    net = ck.get("ema") or ck.get("model")
    m = net.model if hasattr(net, "model") else net
    nparam = sum(x.numel() for x in m.parameters())
    nbuf = sum(x.numel() for x in m.buffers())
    print(f"{p.parent.name}/{p.name:26s} PARAMS={nparam:,} buffers={nbuf:,}", flush=True)
