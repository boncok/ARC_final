import torch, sys
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head
ck = torch.load(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/init_liteA.pt", weights_only=False)
net = ck["model"]
print(type(net).__name__, "params", sum(p.numel() for p in net.parameters()), "buffers", sum(b.numel() for b in net.buffers()))
print("nc", net.nc, "stride", net.stride.tolist(), "yaml", net.yaml)
for i, l in enumerate(net.model):
    s = sum(p.numel() for p in l.parameters())
    if s: print(" ", i, type(l).__name__, s, getattr(l, "f", None))
h = net.model[-1]
print("head", type(h).__name__, "det_ch", [x[0].conv.in_channels for x in h.cv2])
x = torch.zeros(1, 3, 320, 320)
net.eval()
with torch.no_grad():
    o = net(x)
print("out", type(o).__name__, o[0].shape if isinstance(o, (list, tuple)) else list(o.keys()))
