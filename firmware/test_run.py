# -*- coding: utf-8 -*-
"""POST /run toi ESP32: body = 230400 B RGB888 (320x240) + cau hoi ASCII khong dau.
Vi du: python test_run.py --img <anh> --q "co bao nhieu coc"
Mac dinh http://192.168.4.1/run (board phat AP ESP32S3-INFER / 12345678).
"""
import argparse
import json
import urllib.request

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://192.168.4.1/run")
ap.add_argument("--img", required=True)
ap.add_argument("--q", default="co bao nhieu coc")
a = ap.parse_args()

im = Image.open(a.img).convert("RGB")
if im.size != (320, 240):
    im = im.resize((320, 240), Image.BILINEAR)
body = im.tobytes() + a.q.encode("ascii", "ignore")
req = urllib.request.Request(a.url, data=body, headers={"Content-Type": "application/octet-stream"})
with urllib.request.urlopen(req, timeout=120) as r:
    out = r.read().decode()
print(out)
try:
    d = json.loads(out)
    print(f"\nms_det={d['ms_det']} ms_intent={d['ms_intent']} boxes={len(d['dets'])} intent={d['intent']}")
    print("answer:", d["answer"])
except Exception:
    pass