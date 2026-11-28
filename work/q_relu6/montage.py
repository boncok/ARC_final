import sys, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
d = np.load(sys.argv[1], allow_pickle=True)
names = ["bottle","cup","phone","book","mouse","box","toy_car"]
ims = sorted(Path("work/webdata/ds/images/val").glob("*.jpg"))
W, H = 320, 240
tiles = []
for f in ims:
    im = Image.open(f).convert("RGB").resize((W, H))
    dr = ImageDraw.Draw(im)
    lab = Path("work/webdata/ds/labels/val") / (f.stem + ".txt")
    for l in lab.read_text().splitlines():
        c, x, y, w, h = l.split()
        x, y, w, h = map(float, (x, y, w, h))
        dr.rectangle([(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H], outline=(0,255,0), width=2)
    b = d.get(f.stem + "_b"); s = d.get(f.stem + "_s"); c = d.get(f.stem + "_c")
    if b is not None:
        for (x1,y1,x2,y2), sc, cl in zip(b, s, c):
            dr.rectangle([x1*W, y1*H, x2*W, y2*H], outline=(255,0,0), width=1)
            dr.text((x1*W+2, y1*H+2), names[int(cl)]+"%.2f"%sc, fill=(255,255,0))
    dr.text((4, 4), f.stem[-18:], fill=(255,255,255))
    tiles.append(im)
cols = 4; rows = (len(tiles)+cols-1)//cols
M = Image.new("RGB", (cols*W, rows*H))
for i, t in enumerate(tiles): M.paste(t, ((i%cols)*W, (i//cols)*H))
M.save(sys.argv[2])
print("saved", sys.argv[2])
