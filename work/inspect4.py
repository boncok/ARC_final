import torch
for c in ["work/soups/soup_v18.pt","work/runs/q_liteH/weights/last.pt","work/runs/q_liteF/weights/best.pt","work/runs/q_liteG/weights/best.pt"]:
    o = torch.load(c, map_location="cpu", weights_only=False)
    net = o["model"]
    h = net.model[-1]
    print(c.split("/")[-3], type(h).__name__, "box", getattr(h,"box_ch",None), "cls", getattr(h,"cls_ch",None), "dw", getattr(h,"box_dw",None),
          "head", sum(p.numel() for p in h.parameters()), "total", sum(p.numel() for p in net.parameters()))
