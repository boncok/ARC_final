import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
from ultralytics import YOLO
for p in [r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_liteA/weights/last.pt",
          r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_kdB/weights/best.pt"]:
    net = torch.load(p, map_location="cpu", weights_only=False)["model"]
    h = net.model[-1]
    print(p.split("/")[-3], type(h).__name__, sum(x.numel() for x in net.parameters()), "imgsz", net.args.get("imgsz") if isinstance(net.args, dict) else getattr(net.args, "imgsz", None))
    y = YOLO(p)
    h2 = y.model.model[-1]
    print("   YOLO->", type(h2).__name__, sum(x.numel() for x in y.model.parameters()), "nc", y.model.nc)
