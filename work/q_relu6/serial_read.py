import sys, time, serial
p = sys.argv[1]
s = serial.Serial(p, 115200, timeout=1)
s.setDTR(False); s.setRTS(True); time.sleep(0.1); s.setRTS(False); time.sleep(0.1)
t0 = time.time()
buf = b""
while time.time() - t0 < 15:
    d = s.read(4096)
    if d:
        buf += d
        try: sys.stdout.write(d.decode("utf-8", "replace"))
        except Exception: pass
        sys.stdout.flush()
s.close()
print("\n=== bytes:", len(buf))
