cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/patch_paths2.py <<'PYEOF'
from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")

def sub(f, pairs):
    p = P / f
    s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert a in s, (f, a)
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8")
    print("patched", f)

sub("02_training/detect/synth2.py", [
    ('SRC_IM = ROOT / "01_dataset/ds_local/images/train"', 'SRC_IM = ROOT / "01_dataset/ds_local/images"'),
    ('SRC_LAB = ROOT / "01_dataset/ds_local/labels/train"', 'SRC_LAB = ROOT / "01_dataset/ds_local/labels"'),
    ('bgs = sorted((ROOT / "01_dataset/web/images/train").glob("neg_*.jpg"))',
     'bgs = sorted((ROOT / "01_dataset/web/images").glob("neg_*.jpg"))'),
])

sub("02_training/detect/synth3.py", [
    ('objs = objects_from(SRC / "images/train", SRC / "labels/train", every=2)',
     'objs = objects_from(SRC / "images", SRC / "labels", every=2)'),
    ('bgs = bg_from_local(SRC / "images/train", SRC / "labels/train", every=3)',
     'bgs = bg_from_local(SRC / "images", SRC / "labels", every=3)'),
])

sub("02_training/detect/build_da2_list.py", [
    ('dl = sorted((ROOT / "01_dataset/ds_local/images/train").glob("*.png"))',
     'dl = sorted((ROOT / "01_dataset/ds_local/images").glob("*.png"))'),
    ('extra = [p for p in sorted((ROOT / "01_dataset/ds_all/images/train").glob("*.png")) if p.stem not in stems]',
     'extra = [p for p in sorted((ROOT / "01_dataset/ds_all/images").glob("*.png")) if p.stem not in stems]'),
    ('syn = sorted((ROOT / "work/synth2/320x240/images/train").glob("*.jpg"))[:3000]',
     'syn = sorted((ROOT / "01_dataset/synth2/images").glob("*.jpg"))'),
    ('syn3 = sorted((ROOT / "01_dataset/synth3/images/train").glob("*.jpg"))',
     'syn3 = sorted((ROOT / "01_dataset/synth3/images").glob("*.jpg"))'),
    ('web_neg = sorted((ROOT / "01_dataset/web/images/train").glob("neg_*.jpg"))[:1500]',
     'web_neg = sorted((ROOT / "01_dataset/web/images").glob("neg_*.jpg"))[:1500]'),
    ('web = [p for p in sorted((ROOT / "01_dataset/web/images/train").glob("*.jpg")) if not p.stem.startswith("neg_")]',
     'web = [p for p in sorted((ROOT / "01_dataset/web/images").glob("*.jpg")) if not p.stem.startswith("neg_")]'),
    ('pool = sorted((ROOT / "work/coco_train/images/train").glob("*.jpg"))',
     'pool = sorted((ROOT / "01_dataset/coco/images").glob("*.jpg"))'),
    ('targets = [p for p in pool if (ROOT / "work/coco_train/labels/train" / (p.stem + ".txt")).read_text().strip()]',
     'targets = [p for p in pool if (ROOT / "01_dataset/coco/labels" / (p.stem + ".txt")).read_text().strip()]'),
    ('out = ROOT / "work/ds_mixed/train_da2.txt"', 'out = ROOT / "01_dataset/train_da2.txt"'),
    ('out.write_text("\\n".join(str(p).replace(chr(92), "/") for p in allp) + "\\n", encoding="utf-8")',
     'DS = ROOT / "01_dataset"\nout.parent.mkdir(parents=True, exist_ok=True)\nout.write_text("\\n".join(p.relative_to(DS).as_posix() for p in allp) + "\\n", encoding="utf-8")'),
])
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/patch_paths2.py
cd FINAL_SUBMISSION
cp 01_dataset/train_da2.txt /tmp/train_da2_shipped.txt
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe 02_training/detect/build_da2_list.py
diff /tmp/train_da2_shipped.txt 01_dataset/train_da2.txt > /tmp/manifest.diff; echo "diff lines: $(wc -l < /tmp/manifest.diff)"; head -5 /tmp/manifest.diff
