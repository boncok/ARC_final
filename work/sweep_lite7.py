import sys, copy
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import lite_head, torch
from ultralytics.nn.tasks import parse_model
def mk(ch, nc=7):
    b, n3, n4, n5 = ch
    return {
        "nc": nc, "depth_multiple": 1.0, "width_multiple": 1.0,
        "backbone": [
            [-1, 1, "Conv", [b, 3, 2]], [-1, 1, "Conv", [b, 3, 2]],
            [-1, 2, "C3k2", [b, False, 0.25]],
            [-1, 1, "Conv", [n3, 3, 2]], [-1, 2, "C3k2", [n3, False, 0.25]],
            [-1, 1, "Conv", [n4, 3, 2]], [-1, 2, "C3k2", [n4, False, 0.25]],
            [-1, 1, "Conv", [n5, 3, 2]], [-1, 2, "C3k2", [n5, True]],
            [-1, 1, "SPPF", [n5, 5]], [-1, 2, "C2PSA", [n5]],
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 6], 1, "Concat", [1]], [-1, 2, "C3k2", [n4, False]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 4], 1, "Concat", [1]], [-1, 2, "C3k2", [n3, False]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]], [[-1, 2], 1, "Concat", [1]], [-1, 2, "C3k2", [b, False]],
            [-1, 1, "Conv", [b, 3, 2]], [[-1, 16], 1, "Concat", [1]], [-1, 2, "C3k2", [n3, False]],
            [-1, 1, "Conv", [n3, 3, 2]], [[-1, 13], 1, "Concat", [1]], [-1, 2, "C3k2", [n4, False]],
            [[19, 22, 25], 1, "Detect", [nc]],
        ],
    }
def build(chs, box_ch, cls_ch, box_dw):
    model, _ = parse_model(copy.deepcopy(mk(chs)), ch=3, verbose=False)
    old = model[-1]
    dc = [x[0].conv.in_channels for x in old.cv2]
    lite = lite_head.DetectLite(nc=old.nc, reg_max=old.reg_max, end2end=False, ch=dc,
                                box_ch=box_ch, cls_ch=cls_ch, box_dw=box_dw)
    lite.i, lite.f = old.i, old.f
    lite.stride = torch.tensor([4.0, 8.0, 16.0])
    model[-1] = lite
    return dc, sum(x.numel() for x in model.parameters()), sum(x.numel() for x in lite.parameters())
rows = []
for chs in [(16,40,40,48),(20,32,40,56),(16,32,40,56),(24,32,40,56),(16,32,48,56)]:
    for box_ch, cls_ch in [(16,32),(16,40),(20,32),(20,40),(24,32),(24,40)]:
        try:
            dc, p, hp = build(chs, box_ch, cls_ch, True)
        except Exception as e:
            continue
        if p <= 199_300:
            rows.append((p, chs, box_ch, cls_ch, dc, hp))
rows.sort(reverse=True)
for p, chs, box_ch, cls_ch, dc, hp in rows[:14]:
    print(f"params={p} body={p-hp} ch={chs} box={box_ch} cls={cls_ch}(dw) det={dc} head={hp}")
