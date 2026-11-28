cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/patch_intent_out.py <<'PYEOF'
from pathlib import Path
Q = chr(96)
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
f = P / "02_training/intent/train_export_intent.py"
s = f.read_text(encoding="utf-8")
old = 'OUT = ROOT / "02_training/intent"'
assert old in s
s = s.replace(old, 'OUT = ROOT / "02_training/intent/repro"  # khong ghi de ban dang nap firmware', 1)
f.write_text(s, encoding="utf-8")

r = P / "02_training/README.md"
t = r.read_text(encoding="utf-8")
old2 = "Thư mục " + Q + "intent/repro/" + Q + " chứa kết quả **chạy lại**"
new2 = (Q + "train_export_intent.py" + Q + " ghi kết quả vào " + Q + "intent/repro/" + Q +
        " (không ghi đè bản đang nạp firmware).\n" + old2)
assert old2 in t
t = t.replace(old2, new2, 1)
r.write_text(t, encoding="utf-8")
print("OUT -> repro")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/patch_intent_out.py
cd FINAL_SUBMISSION && F:/tele/edge-ai-challenge-2026-lan-2/_env/tfvenv/Scripts/python.exe 02_training/intent/train_export_intent.py 2>&1 | tail -3
ls 02_training/intent/repro
