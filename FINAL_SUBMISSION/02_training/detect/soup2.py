# -*- coding: utf-8 -*-
"""Weight soup of QAT detector checkpoints; saves a full ultralytics checkpoint."""
import os
import sys, torch
from pathlib import Path
ROOT = Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT / "export" / "relu6"))
sys.path.insert(0, str(ROOT / "work"))
outs = sys.argv[1]
srcs = sys.argv[2:]
ck = []
for s in srcs:
    c = torch.load(ROOT / s, map_location="cpu", weights_only=False)
    c["model"] = c["model"].float()
    c["model"].eval()
    ck.append(c)
    print("loaded", s, sum(p.numel() for p in c["model"].parameters()))
base = ck[0]
sds = [c["model"].state_dict() for c in ck]
acc = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in sds[0].items() if v.dtype.is_floating_point}
for sd in sds:
    for k in acc:
        acc[k] += sd[k].float()
for k in acc:
    acc[k] /= len(sds)
tgt = base["model"].state_dict()
with torch.no_grad():
    for k, v in acc.items():
        tgt[k].copy_(v)
base["model"].train()
torch.save(base, ROOT / outs)
print("saved", outs, "n_src", len(sds))
