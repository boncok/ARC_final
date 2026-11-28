# -*- coding: utf-8 -*-
"""DetectionTrainer that swaps the Detect head for the lite (capacity-rebalanced) head.

The ultralytics trainer always rebuilds the model from the saved yaml, so the lite head
must be re-applied after get_model() and its weights must be restored from the init ckpt.
"""
import os
import sys

import torch

sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402

BOX_CH = int(os.environ.get("BOX", "24"))
CLS_CH = int(os.environ.get("CLS", "48"))
BOX_DW = os.environ.get("BOX_DW", "1") == "1"


class LiteDetectionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        old = model.model[-1]
        chs = [x[0].conv.in_channels for x in old.cv2]
        lite = lite_head.DetectLite(
            nc=old.nc, reg_max=old.reg_max, end2end=False, ch=chs, box_ch=BOX_CH, cls_ch=CLS_CH, box_dw=BOX_DW
        )
        lite.i, lite.f = old.i, old.f
        lite.stride = old.stride.clone()
        lite.bias_init()
        model.model[-1] = lite

        if weights is not None:
            if isinstance(weights, torch.nn.Module):
                net = weights
            else:
                ck = torch.load(weights, map_location="cpu", weights_only=False)
                net = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            sd = net.float().state_dict()
            head_keys = {k: v for k, v in sd.items() if k.startswith(f"model.{lite.i}.")}
            missing, unexpected = lite.load_state_dict(head_keys, strict=False)
            print(f"[lite-trainer] swapped head det_ch={chs} box={BOX_CH} cls={CLS_CH} params={sum(p.numel() for p in lite.parameters())} "
                  f"restored={len(head_keys)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        p = sum(x.numel() for x in model.parameters())
        print(f"[lite-trainer] total params={p}", flush=True)
        assert p <= 200_000, p
        return model
