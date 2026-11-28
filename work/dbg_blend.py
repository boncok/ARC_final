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
ck = torch.load(P, map_location="cpu", weights_only=False)
net = unwrap(ck)
sd = {k: v.detach().float() for k, v in net.state_dict().items()}
int_keys = [k for k, v in net.state_dict().items() if not v.is_floating_point()]
print("int keys:", int_keys[:6], len(int_keys))
# identity reload with float->fp16, int kept
patched = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
net.load_state_dict(patched)
out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups/rt_fixed.pt")
torch.save({"model": net}, out)
p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
print("identity-reload eval", em.evaluate({k: v for k, v in p.items() if k in gt}, gt)[:2])
# and with the old buggy cast
net2 = unwrap(torch.load(P, map_location="cpu", weights_only=False))
net2.load_state_dict({k: v.to(torch.float16) for k, v in sd.items()})
torch.save({"model": net2}, out)
p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
print("all-fp16 cast eval", em.evaluate({k: v for k, v in p.items() if k in gt}, gt)[:2])
for k in int_keys[:6]:
    print(k, net.state_dict()[k].dtype, net.state_dict()[k].flatten()[:4])
