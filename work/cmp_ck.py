# -*- coding: utf-8 -*-
import torch
from pathlib import Path
R = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
def sd_of(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    net = ck.get("ema") or ck.get("model")
    return net, (net.state_dict() if hasattr(net, "state_dict") else net)
net3, sd3 = sd_of(R/"FINAL_VONG_LOAI/models/soup_kd3_c_FINAL.pt")
net2, sd2 = sd_of(R/"qual_work/q_p2a_best.pt")
print("kd3 params", f"{sum(v.numel() for v in sd3.values()):,}", "p2 params", f"{sum(v.numel() for v in sd2.values()):,}")
match = [k for k in sd2 if k in sd3 and sd3[k].shape == sd2[k].shape]
print("matching tensors", len(match), "matching params", f"{sum(sd2[k].numel() for k in match):,}")
print("kd3 backbone keys sample", [k for k in sd3 if k.startswith("model.0.")][:3])
print("kd3 has model.21?", any(k.startswith("model.21.") for k in sd3), "p2 has model.21?", any(k.startswith("model.21.") for k in sd2))
print("kd3 detect head keys", [k for k in sd3 if "cv3" in k][:6])
print("p2  detect head keys", [k for k in sd2 if "cv3" in k][:6])
