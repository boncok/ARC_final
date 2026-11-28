import sys, torch, importlib.util
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
em = importlib.util.module_from_spec(spec); sys.modules["evalq"] = em; spec.loader.exec_module(em)
import detlib

def unwrap(m):
    for _ in range(8):
        if isinstance(m, torch.nn.Module) and hasattr(m, "yaml"):
            return m
        if isinstance(m, dict):
            m = m.get("ema") if m.get("ema") is not None else m.get("model")
        else:
            m = getattr(m, "model", None)
    raise RuntimeError("unwrap")

for path in [r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/runs/q_p2d/weights/last.pt",
             r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/models/p2s_a.pt"]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print("=== ", Path(path).name, "topkeys", list(ck.keys())[:8] if isinstance(ck, dict) else type(ck))
    net = unwrap(ck)
    dts = {}
    for k, v in net.state_dict().items():
        dts[str(v.dtype)] = dts.get(str(v.dtype), 0) + 1
    print("   dtypes", dts, "training", net.training, "args_imgsz", (net.args.get("imgsz") if isinstance(net.args, dict) else None))
    out = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/soups") / ("rt_" + Path(path).stem + ".pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net}, out)
    IMG = ROOT / "qual_ds/images/val"
    gt = em.load_gt(IMG, ROOT / "qual_ds/labels/val")
    keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}
    p = detlib.predict_dir(str(out), IMG, imgsz=[240, 320], conf=0.0005, iou=0.65, tta=False, max_det=100)
    print("   eval", em.evaluate({k: v for k, v in p.items() if k in gt}, gt)[:2], "saved", out)
