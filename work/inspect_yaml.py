import sys, yaml
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
from ultralytics import YOLO
m = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt")
net = m.model
print("params", sum(x.numel() for x in net.parameters()), "buffers", sum(x.numel() for x in net.buffers()))
print("scales", net.yaml.get("scales"))
print("nc", net.yaml.get("nc"))
for i, layer in enumerate(net.model):
    print(i, layer.f, type(layer).__name__, getattr(layer, "c2", ""), end=" | ")
    if hasattr(layer, "out_channels"): print("out", layer.out_channels)
    else: print("")
