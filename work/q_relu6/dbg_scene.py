import sys, random
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6")
from pathlib import Path
import numpy as np
import synth2
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
rg = random.Random(999)
objs = synth2.extract_objects(None)
bgs = synth2.backgrounds()
for i in range(6):
    im, labs = synth2.make_scene(objs, bgs, rg, 320, 240)
    print(i, labs[:3])
    from PIL import Image
    Image.fromarray(im).save(ROOT / ("work/q_relu6/dbg_scene_%d.jpg" % i), quality=90)
