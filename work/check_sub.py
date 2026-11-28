import csv, json, collections, sys
from pathlib import Path
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2")
Q = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
sub = Path(sys.argv[1])
sample = list(csv.DictReader(open(Q / "sample_submission.csv", encoding="utf-8")))
rows = list(csv.DictReader(open(sub, encoding="utf-8")))
print("rows", len(rows), "sample", len(sample))
print("header", list(rows[0].keys()))
order_ok = [r["sample_id"] for r in rows] == [s["sample_id"] for s in sample]
types_ok = all(r["task_type"] == s["task_type"] for r, s in zip(rows, sample))
print("order_ok", order_ok, "types_ok", types_ok)
nb = 0; mx = 0; early = 0; empty = 0; bad = 0; hi = 0
cls_cnt = collections.Counter(); intent = collections.Counter()
seen_ids = set()
for r in rows:
    if r["sample_id"] in seen_ids:
        bad += 1; print("dup", r["sample_id"])
    seen_ids.add(r["sample_id"])
    if r["task_type"] == "INTENT":
        intent[r["prediction"]] += 1
        continue
    d = json.loads(r["prediction"])
    if not d: empty += 1
    mx = max(mx, len(d)); nb += len(d)
    if len(d) > 100: hi += 1
    for o in d:
        cls_cnt[o["class_id"]] += 1
        if not (0 <= o["score"] <= 1): bad += 1
        x1, y1, x2, y2 = o["bbox"]
        if not (0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240): early += 1
print(f"boxes {nb} max/img {mx} empty_imgs {empty} >100 {hi} out_of_bounds {early} bad {bad}")
print("classes", dict(sorted(cls_cnt.items())))
print("intent", dict(intent))
