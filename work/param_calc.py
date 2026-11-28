# -*- coding: utf-8 -*-
import sys, torch
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head
from ultralytics.nn.tasks import DetectionModel
Y = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/configs/yolo11_p2_liteB.yaml"
m = DetectionModel(Y, nc=7, verbose=False)
head = m.model[-1]
chs = [x[0].conv.in_channels for x in head.cv2]
base = sum(p.numel() for p in m.parameters()); hp = sum(p.numel() for p in head.parameters())
print("yaml", Y.split("/")[-1], "chs", chs, "total(plain Detect)", base, "plain head", hp)
print("combo: box,cls,dw -> total / headparams")
for box in (16, 20, 24, 28, 32, 40, 48, 64):
    for cls in (32, 48, 64, 80, 96):
        for dw in (False, True):
            lite = lite_head.DetectLite(nc=7, reg_max=16, ch=chs, box_ch=box, cls_ch=cls, box_dw=dw)
            h = sum(p.numel() for p in lite.parameters())
            tot = base - hp + h
            if tot <= 200000:
                print(f"  box{box:3d} cls{cls:3d} dw{int(dw)} -> {tot:7d}  head {h:6d}  free {200000-tot:5d}")
