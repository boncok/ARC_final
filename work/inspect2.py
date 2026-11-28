import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
cks = ["work/runs/q_liteI/weights/last.pt","work/runs/q_liteI/weights/best.pt","work/runs/q_liteI/weights/epoch170.pt","work/soups/soup_v18.pt","work/runs/q_liteH/weights/last.pt","work/runs/q_liteF/weights/best.pt","work/runs/q_liteG/weights/best.pt"]
for c in cks:
    o = torch.load(c, map_location="cpu", weights_only=False)
    keys = list(o.keys()) if isinstance(o, dict) else type(o).__name__
    obj = o
    for _ in range(10):
        if isinstance(obj, dict):
            obj = obj.get("ema") if obj.get("ema") is not None else obj.get("model")
        elif hasattr(obj, "student_model"):
            obj = obj.student_model
        elif hasattr(obj, "ema") and isinstance(getattr(obj, "ema"), torch.nn.Module):
            obj = obj.ema
        else:
            break
    sd = obj.state_dict() if isinstance(obj, torch.nn.Module) else obj
    ks = [k for k in sd if k.endswith("cv2.2.1.conv.weight")][:1]
    print(c.split("/")[-3] + "/" + c.split("/")[-1], type(obj).__name__, (tuple(sd[ks[0]].shape) if ks else "?"), "n=", len(sd))
