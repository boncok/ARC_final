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
na, nb = unwrap(torch.load(A, weights_only=False)), unwrap(torch.load(B, weights_only=False))
sa, sb = na.state_dict(), nb.state_dict()
only_a = [k for k in sa if k not in sb]
only_b = [k for k in sb if k not in sa]
shape_diff = [k for k in sa if k in sb and sa[k].shape != sb[k].shape]
print("only_a", len(only_a), "only_b", len(only_b), "shape_diff", len(shape_diff))
print("arch layers a", len(na.model), "b", len(nb.model))
print("yaml a", na.yaml.get("scale"), na.yaml.get("nc"))
print("yaml b", nb.yaml.get("scale"), nb.yaml.get("nc"))
print("detect f a", na.model[-1].f, "b", nb.model[-1].f)
print("state a", [tuple(sa[k].shape) for k in list(sa)[:3]])
print("shape_diff sample", [(k, tuple(sa[k].shape), tuple(sb[k].shape)) for k in shape_diff[:5]])
