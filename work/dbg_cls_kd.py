import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
from ultralytics.nn.tasks import load_checkpoint
import kd_aligned2
K = kd_aligned2.install2(offset=1, dis=2.0, dis_cls=0.5)
t, _ = load_checkpoint(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/teacher_q_m320_best.pt")
s, _ = load_checkpoint(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt")
t.args["imgsz"] = 320
s.args["imgsz"] = 320
m = K(t, s)
m.train()
x = torch.rand(2, 3, 320, 320, device="cuda" if torch.cuda.is_available() else "cpu")
dev = next(s.parameters()).device
x = x.to(dev)
s_out = s(x)
t_out = t(x)
def desc(o):
    if isinstance(o, dict):
        return {k: desc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [desc(v) for v in o]
    return tuple(o.shape) if hasattr(o, "shape") else str(o)
print("STUDENT", desc(s_out))
print("TEACHER", desc(t_out))
