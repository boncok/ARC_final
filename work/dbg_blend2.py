import sys, torch, importlib.util
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
em = importlib.util.module_from_spec(spec); sys.modules["evalq"] = em; spec.loader.exec_module(em)
import detlib
IMG = ROOT / "qual_ds/images/val"
gt = em.load_gt(IMG, ROOT / "qual_ds/labels/val")
keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
gt = {k: v for k, v in gt.items() if k in keep}

def unwrap(m):
    for _ in range(8):
        if isinstance(m, torch.nn.Module) and hasattr(m, "yaml"):
            return m
        if isinstance(m, dict):
            m = m.get("ema") if m.get("ema") is not None else m.get("model")
        else:
            m = getattr(m, "model", None)
    raise RuntimeError("unwrap")

P = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_p2d/weights/last.pt"
ckpts = [P, P]
nets, sds = [], []
for ck in ckpts:
    obj = torch.load(ck, map_location="cpu", weights_only=False)
    net = unwrap(obj)
    nets.append(net)
    sds.append({k: v.detach().float() for k, v in net.state_dict().items()})
print("same object?", nets[0] is nets[1])

tot = 2.0
acc = None
for i, w in [(0, 1.0), (1, 1.0)]:
    sd = sds[i]
    if acc is None:
        acc = {k: v * (w / tot) for k, v in sd.items()}
    else:
        for k, v in sd.items():
            if k in acc and acc[k].shape == v.shape:
                acc[k] += v * (w / tot)
net = nets[0]
missing, unexpected = net.load_state_dict({k: v.to(next(net.parameters()).dtype) for k, v in acc.items()}, strict=False)
print("missing", len(missing), "unexpected", len(unexpected))
ref = unwrap(torch.load(P, map_location="cpu", weights_only=False)).state_dict()
diff = max(float((net.state_dict()[k].float() - ref[k].float()).abs().max()) for k in ref)
print("max abs diff vs original", diff)
out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups/rt_blend2.pt")
torch.save({"model": net}, out)
p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
print("blend2 eval", em.evaluate({k: v for k, v in p.items() if k in gt}, gt)[:2])
