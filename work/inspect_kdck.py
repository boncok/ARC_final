import torch
from pathlib import Path
p = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_kda3/weights/last.pt"
ck = torch.load(p, map_location="cpu", weights_only=False)
print("top keys", list(ck.keys()))
m = ck["model"]
print("type", type(m), "has yaml", hasattr(m, "yaml"))
sd = m.state_dict()
ks = list(sd)
print("n keys", len(ks), "first", ks[:3], "last", ks[-3:])
print("has student_model?", any(k.startswith("student_model.") for k in ks))
print("attrs", [a for a in ["model","ema","teacher_model","student_model"] if hasattr(m,a)])
