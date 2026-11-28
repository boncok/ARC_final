import argparse, importlib.util, sys
from pathlib import Path
ROOT = Path("F:/tele/edge-ai-challenge-2026-lan-2")
SOL = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers" / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "scripts")); sys.path.insert(0, str(SOL / "lib")); sys.path.insert(0, str(ROOT / "work"))
spec = importlib.util.spec_from_file_location("evalq", SOL / "scripts" / "04_eval_q.py")
m = importlib.util.module_from_spec(spec); sys.modules["evalq"] = m; spec.loader.exec_module(m)
import detlib

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--width", type=int, default=0)
ap.add_argument("--height", type=int, default=0)
ap.add_argument("--conf", type=float, default=0.0005)
ap.add_argument("--iou", type=float, default=0.65)
ap.add_argument("--max_det", type=int, default=100)
ap.add_argument("--clean", type=int, default=1)
a = ap.parse_args()

IMG = ROOT / "qual_ds/images/val"; LAB = ROOT / "qual_ds/labels/val"
gt = m.load_gt(IMG, LAB)
if a.clean:
    keep = {l.strip() for l in (SOL / "data/val_clean.txt").read_text().splitlines() if l.strip()}
    gt = {k: v for k, v in gt.items() if k in keep}
imgsz = [a.height, a.width] if a.height else a.width
pred = detlib.predict_dir(a.weights, IMG, imgsz=imgsz, conf=a.conf, iou=a.iou, tta=False, max_det=a.max_det)
pred = {k: v for k, v in pred.items() if k in gt}
ap50, ap5095, _ = m.evaluate(pred, gt)
nbox = sum(len(v["boxes"]) for v in pred.values())
print(f"imgsz={imgsz} conf={a.conf} iou={a.iou}  mAP50={ap50:.4f}  mAP50-95={ap5095:.4f}  boxes={nbox}")
