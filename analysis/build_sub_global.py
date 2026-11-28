# -*- coding: utf-8 -*-
"""Dựng submission với hậu xử lý TOÀN CỤC (đã kiểm định hold-out).

Cấu hình: conf 0.0005, NMS IoU 0.65, max_det 100, input 320×240 không TTA.
Kiểm định trên 320 ảnh val sạch (chia đôi fit/eval): per-class KHÔNG hơn global
(Δ = −0.0005) ⇒ dùng global cho an toàn, tránh overfit 320 ảnh.
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\tele\edge-ai-challenge-2026-lan-2")
Q = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
SOL = Q / "QUALIFIER_SOLUTION"
sys.path.insert(0, str(SOL / "lib"))
import detlib

W, H = 320, 240
CONF = 0.0005
IOU = 0.65
MAX_DET = 100


def predict_test(weights, cache_path, conf=CONF):
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        names = [str(n) for n in z["names"]]
        return {n: {"boxes": z[f"{n}|b"], "scores": z[f"{n}|s"], "cls": z[f"{n}|c"]} for n in names}
    pred = detlib.predict_dir(weights, Q / "test/images", imgsz=320, conf=conf, iou=0.9,
                              tta=False, max_det=300)
    names = sorted(pred)
    np.savez_compressed(cache_path, names=np.array(names),
                        **{f"{n}|b": pred[n]["boxes"] for n in names},
                        **{f"{n}|s": pred[n]["scores"] for n in names},
                        **{f"{n}|c": pred[n]["cls"] for n in names})
    return pred


def apply_global(pred, conf=CONF, iou=IOU, max_det=MAX_DET):
    out = {}
    for name, d in pred.items():
        chunks = []
        for c in range(7):
            m = (d["cls"] == c) & (d["scores"] >= conf)
            if not m.any():
                continue
            r = detlib.nms(d["boxes"][m], d["scores"][m], np.full(int(m.sum()), c), iou_thr=iou)
            if len(r["scores"]):
                bb = r["boxes"].copy()
                bb[:, [0, 2]] = bb[:, [0, 2]].clip(0, W)
                bb[:, [1, 3]] = bb[:, [1, 3]].clip(0, H)
                ok = (bb[:, 2] - bb[:, 0] > 1) & (bb[:, 3] - bb[:, 1] > 1)
                if ok.any():
                    chunks.append((bb[ok], r["scores"][ok], np.full(int(ok.sum()), c)))
        if not chunks:
            out[name] = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "cls": np.zeros(0, int)}
            continue
        bb = np.concatenate([k[0] for k in chunks])
        ss = np.concatenate([k[1] for k in chunks])
        cc = np.concatenate([k[2] for k in chunks])
        if len(ss) > max_det:
            o = np.argsort(-ss)[:max_det]
            bb, ss, cc = bb[o], ss[o], cc[o]
        out[name] = {"boxes": bb, "scores": ss, "cls": cc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "work/runs/q_kd2/weights/best.pt"))
    ap.add_argument("--out", default=str(SOL / "experiments/constrained_200k/results/submission_kd_v5.csv"))
    ap.add_argument("--cache", default=str(ROOT / "qual_work/predcache_test_kd2.npz"))
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    a = ap.parse_args()

    pred = predict_test(a.weights, Path(a.cache), conf=a.conf)
    print(f"raw: {sum(len(v['scores']) for v in pred.values())} dets / {len(pred)} imgs")
    post = apply_global(pred, conf=a.conf, iou=a.iou)
    n = sum(len(v["scores"]) for v in post.values())
    print(f"post: {n} dets ({n/len(post):.1f}/img) @ conf={a.conf} iou={a.iou}")

    intent = {}
    ip = SOL / "results/intent_test_predictions.csv"
    for row in csv.DictReader(open(ip, encoding="utf-8")):
        intent[row["question_id"]] = row["intent"]

    sample = list(csv.DictReader(open(Q / "sample_submission.csv", encoding="utf-8")))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["task_type", "sample_id", "prediction"])
        for row in sample:
            sid = row["sample_id"]
            if row["task_type"] == "DETECTION":
                d = post.get(sid + ".png") or post.get(sid)
                payload = []
                if d is not None and len(d["scores"]):
                    for b, s, c in zip(d["boxes"], d["scores"], d["cls"]):
                        payload.append({"class_id": int(c), "score": round(float(s), 5),
                                        "bbox": [round(float(b[0]), 2), round(float(b[1]), 2),
                                                 round(float(b[2]), 2), round(float(b[3]), 2)]})
                wr.writerow(["DETECTION", sid, json.dumps(payload, separators=(",", ":"))])
            else:
                wr.writerow(["INTENT", sid, intent[sid]])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
