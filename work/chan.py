import torch
p = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_kdB/weights/best.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
def unwrap(m):
    for _ in range(10):
        if isinstance(m, torch.nn.Module):
            if hasattr(m, "student_model"): m = m.student_model; continue
            if hasattr(m, "yaml") and getattr(m, "model", None) is not None: return m
        if isinstance(m, dict):
            m = m.get("ema") if m.get("ema") is not None else m.get("model")
        else:
            m = getattr(m, "model", None)
    raise RuntimeError("unwrap")
net = unwrap(ck)
m = net.model
for i, l in enumerate(m):
    t = type(l).__name__
    info = ""
    if hasattr(l, "conv") and hasattr(l.conv, "conv"):
        c = l.conv.conv
        info = f"{c.in_channels}->{c.out_channels} k{c.kernel_size[0]} s{c.stride[0]}"
    elif hasattr(l, "cv1") and hasattr(l.cv1, "conv"):
        info = f"{l.cv1.conv.in_channels}->{l.cv1.conv.out_channels}"
    elif t == "Detect":
        info = "ch=" + str([x[0].conv.in_channels for x in l.cv2])
    print(i, t, info)
