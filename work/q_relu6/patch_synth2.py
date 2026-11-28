from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/synth2.py")
s = p.read_text(encoding="utf-8")
old = '''    s = 420.0 / max(w, h)
    if s < 1:
        im = im.resize((max(4, int(w * s)), max(4, int(h * s))), Image.BILINEAR)'''
new = '''    s = 420.0 / max(w, h)
    if s < 1:
        im = im.resize((max(4, int(w * s)), max(4, int(h * s))), Image.BILINEAR)
    # random crop then resize to the target frame (object scale varies naturally)
    w, h = im.size
    if s >= 1 and rng_global[0] is not None:
        r = rng_global[0]
        ar = 320.0 / 240.0
        cw = int(round(h * ar)) if w >= h * ar else w
        chh = int(round(cw / ar))
        if cw < w or chh < h:
            x0 = r.randint(0, max(0, w - cw)); y0 = r.randint(0, max(0, h - chh))
            im = im.crop((x0, y0, x0 + cw, y0 + chh))
        out = cv2.resize(np.array(im)[:, :, ::-1], (W_TARGET, H_TARGET), interpolation=cv2.INTER_AREA)
        return out'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('def load_bg(p):', 'rng_global = [None]\nW_TARGET, H_TARGET = 320, 240\n\n\ndef load_bg(p):', 1)
old2 = '''    bg = load_bg(rng.choice(bgs))'''
new2 = '''    rng_global[0] = rng
    W_TARGET, H_TARGET = W, H
    bg = load_bg(rng.choice(bgs))
    if bg.shape[0] != H or bg.shape[1] != W:
        bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA)'''
assert old2 in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8")
print("patched load_bg")
