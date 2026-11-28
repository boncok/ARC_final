import sys, shutil
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6")
from pathlib import Path
import synth2
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
dst = ROOT / "work/web9"
for sub in ("images/val", "labels/val"):
    d = dst / sub
    if d.exists():
        for f in d.iterdir():
            f.unlink()
    d.mkdir(parents=True, exist_ok=True)
rg = __import__("random").Random(4242)
web = synth2.backgrounds()
web = [p for p in web if "commons" in str(p) or "neg_" in str(p)]
poses = {}
for t in range(16):
    synth2.make_scene([], web, rg, 320, 240)
names = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
objs = synth2.extract_objects(None)
byc = {}
for c, crop, mask in objs:
    byc.setdefault(c, []).append((crop, mask))
take = {0: 2, 1: 1, 2: 1, 3: 1, 4: 1}
k = 0
for c, n in take.items():
    for j in range(n):
        crop, mask = byc[c][(k * 7 + j * 13) % len(byc[c])]
        im, labs = synth2.make_scene([(c, crop, mask)], web, rg, 320, 240)
        stem = "v_s2_%s_%02d" % (names[c], j)
        from PIL import Image
        Image.fromarray(im).save(dst / "images/val" / (stem + ".jpg"), quality=85)
        (dst / "labels/val" / (stem + ".txt")).write_text("\n".join(labs) + ("\n" if labs else ""))
        print(stem, len(labs))
        k += 1
