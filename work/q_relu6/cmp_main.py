import hashlib, pathlib, sys
a = pathlib.Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/firmware/baseline/main")
b = pathlib.Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION/03_firmware/esp32s3_infer/main")
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
fa = {p.relative_to(a).as_posix(): p for p in a.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
fb = {p.relative_to(b).as_posix(): p for p in b.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
onlya = sorted(set(fa) - set(fb)); onlyb = sorted(set(fb) - set(fa))
diff = sorted(k for k in set(fa) & set(fb) if h(fa[k]) != h(fb[k]))
print("files a:", len(fa), "b:", len(fb))
print("only in firmware/baseline:", onlya)
print("only in package:", onlyb)
print("content differs:", diff)
