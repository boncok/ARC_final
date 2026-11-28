import torch
from pathlib import Path
ck = torch.load(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt", map_location="cpu", weights_only=False)
net = ck["model"] if isinstance(ck, dict) else ck
if hasattr(net, "model") and not hasattr(net, "yaml"):
    net = net.model
print("total", sum(p.numel() for p in net.parameters()))
for i, layer in enumerate(net.model):
    n = sum(p.numel() for p in layer.parameters())
    ch = ""
    try:
        from ultralytics.nn.modules.conv import Conv
        if isinstance(layer, Conv):
            ch = f"{layer.conv.in_channels}->{layer.conv.out_channels} k{layer.conv.kernel_size}"
    except Exception:
        pass
    print(f"{i:2d} {type(layer).__name__:12s} {n:7d} {ch}")
