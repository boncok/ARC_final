import torch, json
p = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_kdB/weights/best.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
m = ck["ema"] if ck.get("ema") is not None else ck["model"]
for _ in range(6):
    if hasattr(m, "student_model"): m = m.student_model; continue
    if hasattr(m, "yaml"): break
    m = getattr(m, "model", None)
net = m
y = net.yaml
print("scale", y.get("scale"), "nc", y.get("nc"), "depth_mult", y.get("depth_multiple"), "width_mult", y.get("width_mult"), "max_ch", y.get("max_channels"))
head = net.model[-1]
print("reg_max", head.reg_max, "nc", head.nc, "no", head.no, "nl", head.nl, "ch tuple", getattr(head, "ch", None), getattr(head,"cv2")[0][0])
tot = 0
for name, mod in head.named_children():
    s = sum(x.numel() for x in mod.parameters())
    tot += s
    print(" ", name, s)
print("head total", tot, "model total", sum(x.numel() for x in net.parameters()))
rows = []
for i, layer in enumerate(net.model):
    s = sum(x.numel() for x in layer.parameters())
    if s: rows.append((i, type(layer).__name__, s))
print(rows)
