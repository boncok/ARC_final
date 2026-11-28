from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/synth3.py")
s = p.read_text(encoding="utf-8")

old_obj = '''            c, *b = l.split()
            got = grab(p, list(map(float, b)))'''
new_obj = '''            c, *b = l.split()
            got = grab(src_im.parents[1] / "labels/blank.png" if False else p, list(map(float, b)))'''
assert old_obj in s
s = s.replace(old_obj, new_obj, 1)

old_sig = '''def grab(p, b, pad=0.06):'''
new_sig = '''def grab(p, b, pad=0.0):'''
assert old_sig in s
s = s.replace(old_sig, new_sig, 1)

old_mask = '''        m = np.zeros((h, w), np.uint8)
        if lp.exists():'''
new_mask = '''        m = np.zeros((h, w), np.uint8)
        if not lp.exists() or not lp.read_text().strip():
            continue  # background must have had objects (full scene, no black bands)
        if lp.exists():'''
assert old_mask in s
s = s.replace(old_mask, new_mask, 1)
p.write_text(s, encoding="utf-8")
print("patched synth3")
