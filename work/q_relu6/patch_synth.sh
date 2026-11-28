cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/patch_synth.py <<'PYEOF'
from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")

f = P / "02_training/detect/synth2.py"
s = f.read_text(encoding="utf-8")
old = '    bgs = sorted((ROOT / "work/webdata/commons").glob("*/*.jpg"))\n'
assert old in s, "synth2 bg line"
s = s.replace(old, '    # Bo nop chi kem phan negative cua tap web (khong kem anh Commons da tai ve)\n', 1)
s = s.replace('''    for extra in ("real_case.png", "real_case2.png"):
        p = ROOT / "work/q_relu6" / extra
        if p.exists():
            bgs.append(p)
''', "")
s = s.replace('outroot = ROOT / "work/synth2" / ("%dx%d" % (a.w, a.h))',
              'outroot = ROOT / "02_training/_work/synth2" / ("%dx%d" % (a.w, a.h))')
f.write_text(s, encoding="utf-8")

f = P / "02_training/detect/synth3.py"
s = f.read_text(encoding="utf-8")
s = s.replace('OUT = ROOT / "work/synth3/320x240"',
              'OUT = ROOT / "02_training/_work/synth3" / "320x240"')
s = s.replace('SRC = ROOT / "work/ds_local"', 'SRC = ROOT / "01_dataset/ds_local"')
f.write_text(s, encoding="utf-8")

# doc updates
f = P / "00_docs/02_TAI_LAP_END_TO_END.md"
s = f.read_text(encoding="utf-8")
Q = chr(96)
old = '''# ảnh tổng hợp nền web (synth2) - cần thư mục ảnh nền nếu muốn tái tạo y hệt
$PY 02_training/detect/synth2.py
# ảnh tổng hợp nền in-domain đã inpaint box (synth3) - dùng 01_dataset/ds_local
$PY 02_training/detect/synth3.py'''
new = '''# ảnh tổng hợp nền web (synth2) -> 02_training/_work/synth2/320x240
# (bộ nộp chỉ kèm 1.500 ảnh negative làm nền; muốn y hệt bản gốc thì tải thêm
#  ảnh Commons bằng 02_training/detect/fetch_commons.py rồi thêm lại vào backgrounds())
$PY 02_training/detect/synth2.py
# ảnh tổng hợp nền in-domain đã inpaint box (synth3) -> 02_training/_work/synth3/320x240
$PY 02_training/detect/synth3.py'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace("# -> 02_training/intent/{textcnn_int8.tflite, textcnn_model.cc, textcnn_model.h, metrics.json}",
              "# -> 02_training/intent/repro/{textcnn_int8.tflite, textcnn_model.cc, textcnn_model.h, metrics.json}\n"
              "#    (ban dang nap firmware nam o 02_training/intent/, hash 9597811a..., khong bi ghi de)")
f.write_text(s, encoding="utf-8")
print("synth + doc patched")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/patch_synth.py
cd FINAL_SUBMISSION
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe -m py_compile 02_training/detect/synth2.py 02_training/detect/synth3.py && echo COMPILE_OK
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
bash ../work/q_relu6/mksums.sh | tail -2
sha256sum -c SHA256SUMS.txt --quiet | head -3; echo VERIFY_DONE
