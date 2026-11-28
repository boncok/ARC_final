# -*- coding: utf-8 -*-
import os, sys
from pathlib import Path
OUT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
sys.path.insert(0, str(OUT / "solution/lib")); sys.path.insert(0, str(OUT / "work"))
os.chdir(OUT)
import torch, glob
import lite_head, kd_aligned3
from ultralytics import YOLO

ck = str(OUT / "work/soups/soup_v18.pt")
m = YOLO(ck)
net = m.model.float()
sd0 = {k: v.clone() for k, v in net.state_dict().items()}
print("params", sum(p.numel() for p in net.parameters()), "head", type(net.model[-1]).__name__, "stride", net.stride.tolist(), "imgsz", getattr(net.args, "imgsz", None))

install = kd_aligned3.install3(offset=1, dis=2.0, dis_cls=0.5, dis_p2=1.0, t_p2_idx=2)
kd = install(str(OUT / "models/teacher_q_m320_best.pt"), net)
sd1 = net.state_dict()
worst = max((float((sd1[k].float() - sd0[k].float()).abs().max()), k) for k in sd0 if k in sd1)
print("max student weight change after wrapping:", worst)
print("n params student", sum(p.numel() for p in net.parameters()), "projectors", sum(p.numel() for p in kd.projector.parameters()) + sum(p.numel() for p in kd.p2_proj.parameters()))
print("feats_idx", getattr(kd, "feats_idx", None), "teacher_feats_idx", getattr(kd, "teacher_feats_idx", None), "offset", getattr(kd, "offset", None), "n_used", getattr(kd, "n_used", None))
