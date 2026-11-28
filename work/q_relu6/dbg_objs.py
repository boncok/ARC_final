import sys
sys.path.insert(0, r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6")
from pathlib import Path
from PIL import Image
import numpy as np, cv2
import synth2
ROOT = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")
objs = synth2.extract_objects(None)
print("objs", len(objs))
tiles = []
for c, crop, mask in objs[:12]:
    o = cv2.resize(crop, (160, 160)); a = cv2.resize(mask, (160, 160))
    bg = np.full((160, 160, 3), 255, np.uint8)
    af = (a.astype(np.float32) / 255)[:, :, None]
    tiles.append((bg * (1 - af) + o * af).astype(np.uint8)[:, :, ::-1])
M = np.zeros((480, 640, 3), np.uint8)
for i, t in enumerate(tiles):
    M[(i // 4) * 160:(i // 4 + 1) * 160, (i % 4) * 160:(i % 4 + 1) * 160] = t
Image.fromarray(M).save(ROOT / "work/q_relu6/obj_samples.jpg", quality=92)
print("saved")
