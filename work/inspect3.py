import torch
for c in ["work/runs/q_liteI/weights/last.pt","work/runs/q_liteH/weights/last.pt","work/soups/soup_v18.pt"]:
    o = torch.load(c, map_location="cpu", weights_only=False)
    m = o["model"] if isinstance(o, dict) else o
    net = m
    for _ in range(5):
        if hasattr(net, "student_model"): net = net.student_model
        else: break
    print(c, type(net).__name__, "params", sum(p.numel() for p in net.parameters()))
    print("  head", type(net.model[-1]).__name__, "nc", net.model[-1].nc, "keys head", [k for k in net.state_dict() if k.startswith("model.26.")][:6])
    y = getattr(net, "yaml", None)
    print("  yaml_file", (y or {}).get("yaml_file") if isinstance(y, dict) else None, "| head tail", str((y or {}).get("head", ""))[:120] if isinstance(y, dict) else None)
    print("  args imgsz", getattr(getattr(net, "args", None), "imgsz", None), "dis", getattr(getattr(net,"args",None),"distill_model",None))
