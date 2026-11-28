import sys, copy
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import torch
import lite_head
from ultralytics.nn.tasks import parse_model


def mk(ch, box_ch, cls_ch, nc=7):
    b, n3, n4, n5 = ch
    return {
        "nc": nc, "depth_multiple": 1.0, "width_multiple": 1.0,
        "backbone": [
            [-1, 1, "Conv", [b, 3, 2]],
            [-1, 1, "Conv", [b, 3, 2]],
            [-1, 2, "C3k2", [b, False, 0.25]],
            [-1, 1, "Conv", [n3, 3, 2]],
            [-1, 2, "C3k2", [n3, False, 0.25]],
            [-1, 1, "Conv", [n4, 3, 2]],
            [-1, 2, "C3k2", [n4, False, 0.25]],
            [-1, 1, "Conv", [n5, 3, 2]],
            [-1, 2, "C3k2", [n5, True]],
            [-1, 1, "SPPF", [n5, 5]],
            [-1, 2, "C2PSA", [n5]],
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 6], 1, "Concat", [1]],
            [-1, 2, "C3k2", [n4, False]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 4], 1, "Concat", [1]],
            [-1, 2, "C3k2", [n3, False]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 2], 1, "Concat", [1]],
            [-1, 2, "C3k2", [b, False]],
            [-1, 1, "Conv", [b, 3, 2]],
            [[-1, 16], 1, "Concat", [1]],
            [-1, 2, "C3k2", [n3, False]],
            [-1, 1, "Conv", [n3, 3, 2]],
            [[-1, 13], 1, "Concat", [1]],
            [-1, 2, "C3k2", [n4, False]],
            [[19, 22, 25], 1, "Detect", [nc]],
        ],
    }


def build(cfg, box_ch, cls_ch):
    model, save = parse_model(copy.deepcopy(cfg), ch=3, verbose=False)
    old = model[-1]
    chs = [x[0].conv.in_channels for x in old.cv2]
    lite = lite_head.DetectLite(nc=old.nc, reg_max=old.reg_max, end2end=False, ch=chs, box_ch=box_ch, cls_ch=cls_ch)
    lite.i, lite.f, lite.stride = old.i, old.f, old.stride
    model[-1] = lite
    p = sum(x.numel() for x in model.parameters())
    hp = sum(x.numel() for x in lite.parameters())
    return model, chs, p, hp


cands = []
for chs in [(24, 32, 48, 64), (24, 40, 64, 64), (16, 32, 48, 64), (24, 32, 40, 48)]:
    for box_ch, cls_ch in [(32, 64), (24, 64), (32, 48), (24, 48)]:
        cfg = mk(chs, box_ch, cls_ch)
        try:
            model, dc, p, hp = build(cfg, box_ch, cls_ch)
        except Exception as e:
            print(chs, box_ch, cls_ch, "ERR", e); continue
        print(f"ch={chs} box={box_ch} cls={cls_ch} det_ch={dc} params={p} head={hp}", "OK" if p <= 199500 else "over")
