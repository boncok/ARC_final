from pathlib import Path
PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = PKG / "02_training/quantize/eval_real.py"
s = f.read_text(encoding="utf-8")
start = s.index('OUT = ROOT / "work/q_relu6"')
end = s.index("def preprocess(")
new = '''OUT = ROOT / "02_training/eval_out"
# Nguong per-class dang dung trong firmware (model qat_da4, int8). Env THR_D ghi de.
THR = np.array([float(x) for x in os.environ.get(
    "THR_D", "0.450,0.412,0.663,0.638,0.600,0.688,0.587").split(",")])
NAMES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
# Chi giu split dong goi kem trong 01_dataset. Muon do tap khac, dat bien moi truong
# EVAL_IMG_DIR / EVAL_LAB_DIR / EVAL_EXT va dung --split custom.
SPLITS = {
    "val320": dict(img=ROOT / "01_dataset/val_vc/images",
                   lab=ROOT / "01_dataset/val_vc/labels",
                   ext=".png", names=None),
    "custom": dict(img=Path(os.environ.get("EVAL_IMG_DIR", ROOT / "01_dataset/val_vc/images")),
                   lab=Path(os.environ.get("EVAL_LAB_DIR", ROOT / "01_dataset/val_vc/labels")),
                   ext=os.environ.get("EVAL_EXT", ".png"), names=None),
}


def split_files(split):
    s = SPLITS[split]
    files = sorted(s["img"].glob("*" + s["ext"]))
    if split == "val320":
        keep = {n[:-4] for n in C.eval_names(320)}
        files = [f for f in files if f.stem in keep]
    return files


'''
s = s[:start] + new + s[end:]
s = s.replace('ap.add_argument("--split", default="val320")', 'ap.add_argument("--split", default="val320", choices=list(SPLITS))')
f.write_text(s, encoding="utf-8")
print("eval_real patched")
