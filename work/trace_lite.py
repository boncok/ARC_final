import sys, copy
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work")
import torch, yaml
from ultralytics.nn.tasks import parse_model
cfg = yaml.safe_load(open(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/configs/yolo11_p2_lite.yaml", encoding="utf-8"))
model, save = parse_model(copy.deepcopy(cfg), ch=3, verbose=False)
model.eval()
x = torch.zeros(1, 3, 320, 320); y = []
for i, m in enumerate(model):
    if m.f != -1:
        x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
    try:
        x = m(x)
    except Exception as e:
        print("FAIL layer", i, type(m).__name__, "f", m.f, e); break
    y.append(x if m.i in save else None)
    print(i, type(m).__name__, [tuple(t.shape) for t in x] if isinstance(x, list) else (tuple(x.shape) if torch.is_tensor(x) else type(x).__name__))
print("params", sum(p.numel() for p in model.parameters()))
