# -*- coding: utf-8 -*-
"""BƯỚC 08: Dựng submission.csv (TTA + NMS + bbox pixel)

Pipeline Edge AI Challenge 2026 - vòng loại (7 lớp, ảnh 320x240).
Chạy:  <python> QUALIFIER_SOLUTION/scripts/08_build_sub.py
"""
"""Build submission.csv for the qualifier round (4000 DETECTION + 4000 INTENT rows).

- DETECTION: ultralytics predictions (optional TTA), union+NMS across models,
  bbox = pixel [x_min, y_min, x_max, y_max] on the original 320x240 image.
- INTENT: predictions from qual_work/intent_test_predictions.csv ("intent" column).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

# --- đường dẫn (portable: tính từ vị trí file, không hard-code) -------------
SOL = Path(__file__).resolve().parents[1]      # thư mục QUALIFIER_SOLUTION
DATA = Path(__import__("os").environ.get("LAN2_DATA") or (SOL.parent / "data"))                              # thư mục ...-qualifiers (train/, test/)
WORK = SOL                                     # nơi ghi dataset / runs / results
Q = DATA
sys.path.insert(0, str(SOL / "lib"))
import detlib  # noqa: F401  (CPU NMS patch + fuse helpers)

W, H = 320, 240


def predict(models, imgsz, tta, conf, iou, max_det):
    src = Q / "test/images"
    per_model = []
    for m in models:
        print(f"  predict {Path(m).parent.parent.name} @{imgsz} tta={tta}", flush=True)
        per_model.append(detlib.predict_dir(m, src, imgsz=imgsz, conf=conf, iou=iou,
                                            tta=tta, max_det=max_det))
    names = sorted(per_model[0])
    fused = {}
    for n in names:
        ps = [p[n] for p in per_model if n in p]
        if len(ps) == 1:
            fused[n] = ps[0]
            continue
        bs = np.concatenate([p["boxes"] for p in ps])
        sc = np.concatenate([p["scores"] for p in ps])
        cl = np.concatenate([p["cls"] for p in ps])
        fused[n] = detlib.nms(bs, sc, cl, iou_thr=0.55)
    return fused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms_iou", type=float, default=0.7)
    ap.add_argument("--max_det", type=int, default=100)
    ap.add_argument("--out", default=str(SOL / "results/submission.csv"))
    ap.add_argument("--cache", default=str(SOL / "results/pred_test.npz"))
    a = ap.parse_args()

    cache = Path(a.cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        names = [str(n) for n in z["names"]]
        pred = {n: {"boxes": z[f"boxes_{i}"], "scores": z[f"scores_{i}"], "cls": z[f"cls_{i}"]}
                for i, n in enumerate(names)}
        print("loaded cached predictions:", len(pred))
    else:
        pred = predict(a.models, a.imgsz, bool(a.tta), a.conf, a.nms_iou, 300)
        names = sorted(pred)
        np.savez_compressed(cache, names=np.array(names),
                            **{f"boxes_{i}": pred[n]["boxes"] for i, n in enumerate(names)},
                            **{f"scores_{i}": pred[n]["scores"] for i, n in enumerate(names)},
                            **{f"cls_{i}": pred[n]["cls"] for i, n in enumerate(names)})
        print("saved pred cache")

    intent = {}
    ip = SOL / "results/intent_test_predictions.csv"
    if ip.exists():
        import csv
        for r in csv.DictReader(open(ip, encoding="utf-8")):
            intent[r["question_id"]] = r["intent"]
    print("intent predictions:", len(intent))

    sample = list(__import__("csv").DictReader(open(Q / "sample_submission.csv", encoding="utf-8")))
    rows = []
    n_box = 0
    for r in sample:
        if r["task_type"] == "DETECTION":
            key = r["sample_id"]
            d = pred.get(key + ".png") or pred.get(key) or {"boxes": np.zeros((0, 4)),
                                                            "scores": np.zeros(0),
                                                            "cls": np.zeros(0, dtype=int)}
            boxes, scores, cls = d["boxes"], d["scores"], d["cls"]
            order = np.argsort(-scores)[:a.max_det]
            items = []
            for i in order:
                x1, y1, x2, y2 = [float(v) for v in boxes[i]]
                x1, y1 = max(0.0, min(x1, W)), max(0.0, min(y1, H))
                x2, y2 = max(0.0, min(x2, W)), max(0.0, min(y2, H))
                if x2 <= x1 + 0.5 or y2 <= y1 + 0.5:
                    continue
                items.append({"class_id": int(cls[i]), "score": round(float(scores[i]), 5),
                              "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
            n_box += len(items)
            rows.append({"task_type": "DETECTION", "sample_id": key,
                         "prediction": json.dumps(items, separators=(",", ":"))})
        else:
            rows.append({"task_type": "INTENT", "sample_id": r["sample_id"],
                         "prediction": intent.get(r["sample_id"], "EXIST")})

    import csv
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task_type", "sample_id", "prediction"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} rows, {n_box} boxes "
          f"({n_box/4000:.1f}/image)")


if __name__ == "__main__":
    main()
