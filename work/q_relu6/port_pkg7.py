# -*- coding: utf-8 -*-
"""Third pass: package-relative defaults for the trainer + helpers."""
from pathlib import Path

PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
D = PKG / "02_training/detect"


def sub(f, pairs):
    p = Path(f); s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        if a not in s:
            print("  MISS", a[:60]); continue
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8")
    print("ok", p.relative_to(PKG).as_posix())


sub(D / "train_qat_sup.py", [
    ('MODEL = os.environ.get("MODEL", str(ROOT / "work/q_relu6/relu6_init.pt"))',
     'MODEL = os.environ.get("MODEL", str(ROOT / "02_training/detect/relu6_init.pt"))'),
    ('TEACHER = os.environ.get("TEACHER", str(ROOT / "models/teacher_q_m320_best.pt"))',
     'TEACHER = os.environ.get("TEACHER", str(ROOT / "02_training/models/teacher_q_m320_best.pt"))'),
    ('DATA = os.environ.get("DATA", str(ROOT / "01_dataset/ds_local/data.yaml"))',
     'DATA = os.environ.get("DATA", str(ROOT / "01_dataset/data_ds_local.yaml"))'),
    ('OUT = os.environ.get("OUT", str(ROOT / "export/relu6/qat_sup.pt"))',
     'OUT = os.environ.get("OUT", str(ROOT / "02_training/models/qat_stage.pt"))'),
    ('for p in ("solution/lib", "work", "work/q_relu6", "export/relu6", "export/qat"):',
     'for p in ("02_training/detect", "02_training/quantize"):'),
])

sub(D / "prep_da2_cache.py", [
    ("lines = [Path(x) for x in (ROOT/'work/ds_mixed/train_da2.txt').read_text(encoding='utf-8').splitlines() if x.strip()]",
     "DS = ROOT / '01_dataset'\n"
     "lines = [DS / x for x in (DS / 'train_da2.txt').read_text(encoding='utf-8').splitlines() if x.strip()]"),
    ("res = ds.cache_labels(ROOT/'work/ds_mixed/train_da2.cache')",
     "res = ds.cache_labels(DS / 'train_da2.cache')"),
])

# ds_local-only list + yaml
ds = PKG / "01_dataset"
names = sorted(p.name for p in (ds / "ds_local/images").glob("*.png"))
(ds / "ds_local/train.txt").write_text(
    "\n".join(f"ds_local/images/{n}" for n in names) + "\n", encoding="utf-8")
(ds / "data_ds_local.yaml").write_text(
    "# Chi dung tap in-domain (giai doan 1 cua chain).\n"
    "path: __DATASET_ROOT__\n"
    "train: ds_local/train.txt\n"
    "val: val_vc/images\n"
    "names:\n  0: bottle\n  1: cup\n  2: phone\n  3: book\n  4: mouse\n  5: box\n  6: toy_car\n",
    encoding="utf-8")
print("ds_local/train.txt", len(names), "imgs")
