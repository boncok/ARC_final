import sys
from pathlib import Path
from PIL import Image
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
labdir = Path(sys.argv[2]); imgdir = Path(sys.argv[3])
names = ["bottle","cup","phone","book","mouse","box","toy_car"]
W,H = 320,240
tiles=[]
for f in sorted(imgdir.glob("*.jpg")):
    from PIL import ImageDraw
    im = Image.open(f).convert("RGB").resize((W,H)); dr=ImageDraw.Draw(im)
    lp = labdir/(f.stem+".txt")
    if lp.exists():
        for l in lp.read_text().splitlines():
            if l.strip():
                c,x,y,w,h=l.split(); x,y,w,h=map(float,(x,y,w,h))
                dr.rectangle([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],outline=(0,255,0),width=2)
    b=d.get(f.stem+"_b"); s=d.get(f.stem+"_s"); c=d.get(f.stem+"_c")
    if b is not None:
        for (x1,y1,x2,y2),sc,cl in zip(b,s,c):
            dr.rectangle([x1*W,y1*H,x2*W,y2*H],outline=(255,0,0),width=1)
            dr.text((x1*W+2,y1*H+2),names[int(cl)]+"%.2f"%sc,fill=(255,255,0))
    tiles.append(im)
cols=4; rows=(len(tiles)+cols-1)//cols
M=Image.new("RGB",(cols*W,rows*H))
for i,t in enumerate(tiles): M.paste(t,((i%cols)*W,(i//cols)*H))
M.save(sys.argv[4]); print("ok", sys.argv[4])
