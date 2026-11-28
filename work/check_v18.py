import csv, json, collections
p = r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/submission_kd_v19.csv"
rows = list(csv.DictReader(open(p, encoding="utf-8")))
det = [r for r in rows if r["task_type"] == "DETECTION"]
itn = [r for r in rows if r["task_type"] == "INTENT"]
nb = 0; n50 = 0; oob = 0; empty = 0; mx = 0; cls = collections.Counter(); bad = 0
for r in det:
    pl = json.loads(r["prediction"])
    nb += len(pl); mx = max(mx, len(pl))
    if not pl: empty += 1
    for d in pl:
        s = d["score"]
        if s >= 0.5: n50 += 1
        cls[d["class_id"]] += 1
        x1, y1, x2, y2 = d["bbox"]
        if x1 < 0 or y1 < 0 or x2 > 320.01 or y2 > 240.01 or x2 <= x1 or y2 <= y1: oob += 1
print("rows", len(rows), "det", len(det), "intent", len(itn))
print("boxes", nb, ">=0.5", n50, "oob", oob, "empty_img", empty, "max_per_img", mx)
print("intent dist", collections.Counter(r["prediction"] for r in itn))
print("class dist", dict(sorted(cls.items())))
