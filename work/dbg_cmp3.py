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

A = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_p2d/weights/last.pt"
B = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt"
na = unwrap(torch.load(A, weights_only=False))
sa = {k: v.detach().float() for k, v in na.state_dict().items()}
nb = unwrap(torch.load(B, weights_only=False))
sb = {k: v.detach().float() for k, v in nb.state_dict().items()}
# relative difference ranking
rows = []
for k in sa:
    a, b = sa[k], sb[k]
    if a.numel() == 0 or not a.is_floating_point():
        continue
    d = (a - b).abs().mean().item()
    s = a.abs().mean().item() + 1e-9
    rows.append((d / s, d, s, k))
rows.sort(reverse=True)
for r in rows[:8]:
    print(f"{r[0]:.3f} absdiff {r[1]:.5f} scale {r[2]:.5f} {r[3]}")
# blend and eval
acc = {k: 0.5 * sa[k] + 0.5 * sb[k] for k in sa}
na.load_state_dict({k: (v.half() if v.is_floating_point() else v) for k, v in acc.items()})
out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups/rt_ab.pt")
torch.save({"model": na}, out)
p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
print("blend A+B", em.evaluate({k: v for k, v in p.items() if k in gt}, gt)[:2])
