# -*- coding: utf-8 -*-
"""STAGE A2 - FP32 reference detections/mAP from the ultralytics torch model (CPU only).

Writes export/out/pred_fp32_torch.npz and export/out/metrics_fp32_torch.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "export"))
sys.path.insert(0, str(ROOT / "solution" / "lib"))
sys.path.insert(0, str(ROOT / "work"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--outdir", default="export/out")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    outdir = Path(a.outdir) if Path(a.outdir).is_absolute() else ROOT / a.outdir

    import tflite_common as C
    import lite_head  # noqa: F401  register DetectLite for torch.load
    lite_head.register()
    import detlib

    names = C.eval_names(a.limit)
    gt, M = C.load_gt(names)
    print(f"[A2] eval on {len(gt)} clean-val images (torch, {a.device})", flush=True)

    t0 = time.time()
    pred = detlib.predict_dir(a.weights, C.IMG_DIR, imgsz=[C.IMG_H, C.IMG_W], conf=C.CONF_THR,
                              iou=C.NMS_IOU, tta=False, max_det=C.MAX_DET, device=a.device)
    dt = time.time() - t0
    pred = {k: v for k, v in pred.items() if k in gt}
    # only the subset of images requested
    pred = {k: pred[k] for k in names if k in pred}

    ap50, ap5095, per = M.evaluate(pred, gt, f"[A2] torch FP32 ({Path(a.weights).name})")
    nbox = sum(len(v["boxes"]) for v in pred.values())
    C.save_preds(outdir / "pred_fp32_torch.npz", pred)
    meta = {"model": str(a.weights), "n_images": len(gt), "n_boxes": int(nbox),
            "map50": ap50, "map50_95": ap5095,
            "ms_per_image_end2end": dt * 1000.0 / max(len(pred), 1),
            "conf": C.CONF_THR, "iou": C.NMS_IOU, "max_det": C.MAX_DET,
            "per_class_ap50": {str(k): v for k, v in per.items() if v is not None}}
    (outdir / "metrics_fp32_torch.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[A2] mAP50={ap50:.4f} mAP50-95={ap5095:.4f} boxes={nbox} "
          f"{dt*1000/len(pred):.1f} ms/img end-to-end")


if __name__ == "__main__":
    main()
