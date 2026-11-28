# -*- coding: utf-8 -*-
"""Rewrite hard-coded absolute paths in FINAL_SUBMISSION/02_training to package-relative."""
import re
from pathlib import Path

PKG = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
ROOT_EXPR = 'Path(os.environ.get("PKG_ROOT") or Path(__file__).resolve().parents[2])'

# generic absolute roots -> package-relative expression
GEN = [
    ('Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI")', ROOT_EXPR),
    ('Path(r"F:\\tele\\edge-ai-challenge-2026-lan-2")', ROOT_EXPR + ".parent"),
    ('r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6/train_qat_sup.py"',
     'str(Path(__file__).resolve().parent / "train_qat_sup.py")'),
    ('r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/q_relu6"', 'str(Path(__file__).resolve().parent)'),
    ('r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/work/webdata/commons"', 'str(ROOT / "01_dataset/web_raw")'),
    # data layout remaps (old work/... -> packaged 01_dataset/...)
    ('ROOT / "work/ds_local/', 'ROOT / "01_dataset/ds_local/'),
    ('ROOT / "work/ds_all/', 'ROOT / "01_dataset/ds_all/'),
    ('ROOT / "work/synth3/320x240/', 'ROOT / "01_dataset/synth3/'),
    ('ROOT / "work/synth/320x240/', 'ROOT / "01_dataset/synth2/'),
    ('ROOT / "work/webdata/ds/', 'ROOT / "01_dataset/web/'),
    ('ROOT / "work/coco/', 'ROOT / "01_dataset/coco/'),
    # val320 split -> packaged val_vc
    ('Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/images")', 'ROOT / "01_dataset/val_vc/images"'),
    ('Path(r"F:/tele/egde-ai-challenge-2026-lan-2-qualifiers/train/labels")', 'ROOT / "01_dataset/val_vc/labels"'),
    ('Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/images/val")', 'ROOT / "01_dataset/val_vc/images"'),
    ('Path(r"F:/tele/edge-ai-challenge-2026-lan-2/qual_ds/labels/val")', 'ROOT / "01_dataset/val_vc/labels"'),
]

changed = []
for f in sorted((PKG / "02_training").rglob("*.py")):
    s0 = s = f.read_text(encoding="utf-8")
    for a, b in GEN:
        s = s.replace(a, b)
    if s != s0 and not re.search(r"^\s*import os\b", s, re.M):
        # insert import os after the module docstring / first import block
        lines = s.splitlines()
        ins = 0
        for i, l in enumerate(lines[:40]):
            if l.startswith(("import ", "from ")):
                ins = i
                break
        lines.insert(ins, "import os")
        s = "\n".join(lines) + "\n"
    if s != s0:
        f.write_text(s, encoding="utf-8")
        changed.append(f.relative_to(PKG).as_posix())

print("patched", len(changed))
for c in changed:
    print("  ", c)
