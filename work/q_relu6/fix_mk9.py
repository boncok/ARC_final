from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/synth2.py")
s = p.read_text(encoding="utf-8")
old = """    for _ in range(n):
        c, crop, mask = rng.choice(objs)"""
new = """    for _ in range(n):
        if not objs:
            break
        c, crop, mask = rng.choice(objs)"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("guarded")
