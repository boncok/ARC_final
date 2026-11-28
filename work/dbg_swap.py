import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head
from ultralytics.nn.tasks import DetectionModel
Y = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/configs/yolo11_p2_liteB.yaml"
m = DetectionModel(Y, nc=7, verbose=False)
old = m.model[-1]
chs = [x[0].conv.in_channels for x in old.cv2]
lite = lite_head.DetectLite(nc=old.nc, reg_max=old.reg_max, end2end=False, ch=chs, box_ch=24, cls_ch=48)
print("chs", chs, "old head", sum(p.numel() for p in old.parameters()), "lite head", sum(p.numel() for p in lite.parameters()))
m.model[-1] = lite
print("total after swap", sum(p.numel() for p in m.parameters()))
# now load liteI ckpt and swap in trainer style
ck = torch.load(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_liteI/weights/last.pt", map_location="cpu", weights_only=False)
net = ck["model"]
print("ckpt total", sum(p.numel() for p in net.parameters()), "ckpt head", sum(p.numel() for p in net.model[-1].parameters()), type(net.model[-1]).__name__)
print("ckpt layer count", len(net.model))
