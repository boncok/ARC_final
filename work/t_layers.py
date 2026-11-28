import sys, torch
sys.path.insert(0, "work")
torch.set_grad_enabled(False)
from ultralytics import YOLO
y = YOLO("models/teacher_q_m320_best.pt")
net = y.model
print("nc", net.yaml.get("nc"), "stride", list(net.stride))
for i, l in enumerate(net.model):
    f = getattr(l, "f", None)
    try:
        ch = getattr(l, "c2", None) or getattr(l, "out_channels", None)
    except Exception:
        ch = None
    print(i, l.__class__.__name__, "f=", f, "c2=", ch)
# forward with hooks to learn shapes
x = torch.zeros(1, 3, 320, 320)
outs = {}
for i, l in enumerate(net.model):
    h = l.register_forward_hook(lambda m, inp, out, i=i: outs.setdefault(i, out))
y.model(x)
for i in sorted(outs):
    o = outs[i]
    if torch.is_tensor(o):
        print("hook", i, tuple(o.shape))
    elif isinstance(o, (list, tuple)):
        print("hook", i, "list", [tuple(t.shape) if torch.is_tensor(t) else type(t).__name__ for t in o])
    else:
        print("hook", i, type(o).__name__)
