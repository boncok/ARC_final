# -*- coding: utf-8 -*-
"""Doc log serial ESP32-S3 (mac dinh COM6, 115200). --reset gui xung RTS (best-effort).
Chay trong IDF python env (co pyserial) hoac venv neu da cai pyserial.
"""
import argparse
import sys
import time

import serial

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="COM6")
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--reset", action="store_true")
ap.add_argument("--out", default="")
a = ap.parse_args()

s = serial.Serial(a.port, 115200, timeout=0.2)
if a.reset:
    s.dtr = False
    s.rts = True
    time.sleep(0.1)
    s.rts = False
t0 = time.time()
buf = b""
while time.time() - t0 < a.seconds:
    b = s.read(4096)
    if b:
        sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()
        buf += b
s.close()
if a.out:
    with open(a.out, "wb") as f:
        f.write(buf)