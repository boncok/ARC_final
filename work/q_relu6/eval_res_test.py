# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
for p in ("export", "export/relu6", "work", "solution/lib"):
    sys.path.insert(0, str(ROOT / p))
import xpu_patch  # noqa
import lite_head
from ultralytics.nn.modules.conv import Conv
from ultralytics import YOLO
from export_onnx import ExportHead
from tflite_common import decode_outputs
from count_eval import dedup

THR = np.array([0.30,0.35,0.45,0.30,0.35,0.30,0.40])
NAMES = ["bottle","cup","phone","book","mouse","box","toy_car"]


def main():
    w,h = 384,288
    Conv.default_act = nn.ReLU6(inplace=True)
    lite_head.register()
    det = YOLO(str(ROOT/"export/relu6/qat_sup_coco5_rec2.pt")).model.float().eval()
    det.fuse()
    net = ExportHead(det, img_h=h, img_w=w, pad_h=16).eval().to("xpu:0")
    names = ["coco_000000496954","coco_000000244181","coco_000000305343","coco_000000319617","coco_000000544565","coco_000000138241","coco_000000494427","coco_000000051008","coco_000000577735","coco_000000437514"]
    for n in names:
        im = Image.open(ROOT/f"work/coco/images/val/{n}.jpg").convert("RGB").resize((w,h), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1)[None].to("xpu:0")
        with torch.no_grad(): outs=[o.float().cpu().numpy()[0] for o in net(x)]
        if n == names[0]: print('out shapes', [o.shape for o in outs], flush=True)
        d=decode_outputs(outs,conf=0.20,iou=0.50,max_det=1000); b,s,c=dedup(d,0.50)
        cnt=np.zeros(7,int)
        for i in range(len(s)):
            if s[i]>=THR[int(c[i])]: cnt[int(c[i])]+=1
        print(n, "dets>=0.2",len(s), "tableD",{NAMES[k]:int(cnt[k]) for k in range(7) if cnt[k]}, "top", [(NAMES[int(c[i])],round(float(s[i]),2)) for i in np.argsort(-s)[:4]])
    for stem in ("real_case","real_case2"):
        im = Image.open(ROOT/f"work/q_relu6/{stem}.png").convert("RGB").resize((w,h), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1)[None].to("xpu:0")
        with torch.no_grad(): outs=[o.float().cpu().numpy()[0] for o in net(x)]
        d=decode_outputs(outs,conf=0.20,iou=0.50,max_det=1000); b,s,c=dedup(d,0.50)
        print(stem, "dets",[(NAMES[int(c[i])],round(float(s[i]),2)) for i in np.argsort(-s)[:6]])

if __name__ == "__main__":
    main()
