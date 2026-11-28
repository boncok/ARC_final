cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/patch_evalq.py <<'PYEOF'
from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = P / "02_training/quantize/eval_official/scripts/04_eval_q.py"
s = f.read_text(encoding="utf-8")
old = 'DS = SOL / "dataset"                              # dataset YOLO đã chia (bước 01)'
new = ('DS = Path(__import__("os").environ.get("EVAL_DS") or (SOL / "dataset"))   # dataset YOLO\n'
       '# Bo nop dung layout phang: 01_dataset/val_vc/{images,labels}\n'
       'if not (DS / "images/val").exists() and (DATA / "val_vc/images").exists():\n'
       '    DS = DATA / "val_vc"\n'
       'IMG_SUB = "images/val" if (DS / "images/val").exists() else "images"\n'
       'LAB_SUB = "labels/val" if (DS / "labels/val").exists() else "labels"')
assert old in s
s = s.replace(old, new, 1)
s = s.replace('    img_dir = DS / "images/val"', '    img_dir = DS / IMG_SUB')
s = s.replace('    gt = load_gt(img_dir, DS / "labels/val")', '    gt = load_gt(img_dir, DS / LAB_SUB)')
f.write_text(s, encoding="utf-8")

r = P / "02_training/README.md"
t = r.read_text(encoding="utf-8")
Q = chr(96)
old2 = "| " + Q + "eval_official/" + Q + " | script metric chính thức của BTC (" + Q + "04_eval_q.py" + Q + ") |"
new2 = ("| " + Q + "eval_official/" + Q + " | script metric chính thức của BTC (" + Q + "04_eval_q.py" + Q + "); "
        "harness tái lập trong bộ nộp là " + Q + "eval_real.py metric" + Q + " (cùng công thức mAP, dùng chung "
        + Q + "detlib.py" + Q + "). Muốn chạy trực tiếp 04_eval_q.py thì đặt " + Q + "EVAL_DS=01_dataset/val_vc" + Q + " |")
assert old2 in t
t = t.replace(old2, new2, 1)
r.write_text(t, encoding="utf-8")
print("eval_q patched")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/patch_evalq.py
cd FINAL_SUBMISSION
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe -m py_compile 02_training/quantize/eval_official/scripts/04_eval_q.py 02_training/detect/build_da2_list.py 02_training/detect/synth2.py 02_training/detect/synth3.py && echo COMPILE_OK
