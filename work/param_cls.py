import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head
from ultralytics.nn.tasks import DetectionModel
m = DetectionModel(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/configs/yolo11_p2_liteB.yaml", nc=7, verbose=False)
head = m.model[-1]; chs = [x[0].conv.in_channels for x in head.cv2]
base = sum(p.numel() for p in m.parameters()); hp = sum(p.numel() for p in head.parameters())
for cls in (44, 45, 46, 47, 48):
    h = lite_head.DetectLite(nc=7, reg_max=16, ch=chs, box_ch=24, cls_ch=cls, box_dw=True)
    tot = base - hp + sum(p.numel() for p in h.parameters())
    print(f"cls{cls} -> total {tot}  head {sum(p.numel() for p in h.parameters())}")
