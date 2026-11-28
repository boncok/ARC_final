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
sdA = {k: v.detach().float() for k, v in na.state_dict().items()}
nb = unwrap(torch.load(B, weights_only=False))
sdB = {k: v.detach().float() for k, v in nb.state_dict().items()}
buf_keys = [k for k in sdA if not sdA[k].is_floating_point() or k.split(".")[-2:] == ["running_mean", "running_var"] or k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked")]
print("buffer keys", len(buf_keys))
for k in ["model.10.m.0.attn.pe.bn.bias", "model.10.m.0.attn.pe.bn.running_var", "model.10.m.0.attn.pe.bn.running_mean", "model.10.m.0.attn.pe.bn.weight"]:
    print(k, "A", float(sdA[k].mean()), float(sdA[k].max()), "B", float(sdB[k].mean()), float(sdB[k].max()))

def run(name, blend_fn, buf_from="A"):
    base = unwrap(torch.load(A, weights_only=False))
    cur = {k: v.detach().float() for k, v in base.state_dict().items()}
    new = blend_fn(cur, sdA, sdB)
    if buf_from == "A":
        for k in buf_keys:
            new[k] = sdA[k]
    base.load_state_dict({k: (v.half() if v.is_floating_point() else v) for k, v in new.items()})
    out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups") / f"rt_{name}.pt"
    torch.save({"model": base}, out)
    p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
    p = {k: v for k, v in p.items() if k in gt}
    nb_ = sum(len(v["boxes"]) for v in p.values())
    print(f"{name:28s} {em.evaluate(p, gt)[0]:.4f} {em.evaluate(p, gt)[1]:.4f} boxes {nb_}", flush=True)

run("half_bufA", lambda c, a, b: {k: 0.5 * a[k] + 0.5 * b[k] for k in a}, "A")
run("half_bufmix", lambda c, a, b: {k: 0.5 * a[k] + 0.5 * b[k] for k in a}, "mix")
run("half_skip10_bufA", lambda c, a, b: {k: (a[k] if k.startswith("model.10.") else 0.5 * a[k] + 0.5 * b[k]) for k in a}, "A")
run("w80_bufA", lambda c, a, b: {k: 0.8 * a[k] + 0.2 * b[k] for k in a}, "A")
