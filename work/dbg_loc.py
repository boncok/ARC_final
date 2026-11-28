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
na = unwrap(torch.load(A, weights_only=False)); nb = unwrap(torch.load(B, weights_only=False))
print("A layers", [type(m).__name__ for m in na.model][:12])
print("B layers", [type(m).__name__ for m in nb.model][:12])
sdA = {k: v.detach().float() for k, v in na.state_dict().items()}
sdB = {k: v.detach().float() for k, v in nb.state_dict().items()}

def layer_of(k):
    parts = k.split(".")
    return int(parts[1]) if parts[0] == "model" and parts[1].isdigit() else -1

def run(name, layers):
    base = unwrap(torch.load(A, weights_only=False))
    cur = {k: v.detach().float() for k, v in base.state_dict().items()}
    for k in cur:
        if layer_of(k) in layers:
            cur[k] = 0.5 * sdA[k] + 0.5 * sdB[k]
    base.load_state_dict({k: (v.half() if v.is_floating_point() else v) for k, v in cur.items()})
    out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups") / f"rt_loc_{name}.pt"
    torch.save({"model": base}, out)
    p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
    p = {k: v for k, v in p.items() if k in gt}
    print(f"{name:16s} {em.evaluate(p, gt)[0]:.4f} boxes {sum(len(v['boxes']) for v in p.values())}", flush=True)

run("backbone", set(range(0, 11)))
run("neck", set(range(11, 26)))
run("head", {26})
run("L10only", {10})
