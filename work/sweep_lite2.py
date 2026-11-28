import sys, copy
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import torch
import lite_head
from ultralytics.nn.tasks import parse_model
from sweep_lite import mk, build

best = []
for chs in [(16, 24, 32, 40), (16, 24, 32, 48), (16, 24, 40, 48), (16, 32, 40, 48), (24, 32, 32, 40), (20, 28, 36, 44)]:
    for box_ch in [16, 24, 32]:
        for cls_ch in [32, 48, 64]:
            try:
                model, dc, p, hp = build(mk(chs, box_ch, cls_ch), box_ch, cls_ch)
            except Exception as e:
                print(chs, box_ch, cls_ch, "ERR", repr(e)[:60]); continue
            ok = p <= 199500
            print(f"ch={chs} box={box_ch} cls={cls_ch} det={dc} params={p} head={hp}", "OK" if ok else "over")
            if ok:
                best.append((p, chs, box_ch, cls_ch, hp))
best.sort(reverse=True)
print("TOP:", best[:5])
