import sys, traceback
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/solution/lib")
import xpu_patch, torch
import kd_aligned
from ultralytics import YOLO
s = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt").model
t = YOLO(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/teacher_q_m320_best.pt").model
print("student strides", s.stride, "detect f", s.model[-1].f, "i", s.model[-1].i)
print("teacher strides", t.stride, "detect f", t.model[-1].f, "i", t.model[-1].i)
try:
    m = kd_aligned.AlignedDistillationModel(t, s, offset=1, dis=2.0)
    print("OK", m.n_used, m.dis, sum(p.numel() for p in m.projector.parameters()))
except Exception:
    traceback.print_exc()
