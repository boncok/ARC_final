cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat > work/q_relu6/fix_decl.py <<'PYEOF'
from pathlib import Path
Q = chr(96)
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
p = P / "00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md"
s = p.read_text(encoding="utf-8")

old = ("* Link tải weight (Google Drive): **<DÁN_LINK_DRIVE_TAI_DAY>**\n"
       "  * " + Q + "teacher_q_m320_best.pt" + Q + " - 40,5 MB\n"
       "  * " + Q + "relu6_init.pt" + Q + " - 1,19 MB (đã có sẵn trong bộ nộp, không bắt buộc tải)\n"
       "  * SHA-256 mọi file trong bộ nộp: xem " + Q + "SHA256SUMS.txt" + Q + " ở gốc thư mục.")
new = ("* **Weight pretrained đã kèm ngay trong bộ nộp** (không cần tải thêm):\n"
       "  * " + Q + "02_training/models/teacher_q_m320_best.pt" + Q + " - 40,5 MB - sha256 "
       + Q + "ec7d38d4154af012509991f0023c82ae107d6b2478c8fd0e95c3fba1cdd4a21c" + Q + "\n"
       "  * " + Q + "02_training/detect/relu6_init.pt" + Q + " - 1,19 MB (khởi tạo ngẫu nhiên, đầu chain) - sha256 "
       + Q + "5b94f9b3dceb20fc62de38164b6d960495148961b35fe17a5ba8c3f5b8a1fa84" + Q + "\n"
       "  * Nếu BTC yêu cầu link ngoài: chỉ cần upload 2 file trên lên Google Drive và dán link vào đây;\n"
       "    file gốc YOLO11m-COCO (" + Q + "yolo11m.pt" + Q + ") lấy từ bản phát hành chính thức của Ultralytics.\n"
       "  * SHA-256 mọi file trong bộ nộp: xem " + Q + "SHA256SUMS.txt" + Q + " ở gốc thư mục.")
assert old in s, "decl block not found"
s = s.replace(old, new, 1)

old2 = "| 1.632.416 B(sha256 "
new2 = "| 1.632.416 B (sha256 "
assert old2 in s, "bin row"
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8")
print("declaration fixed")
PYEOF
F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe work/q_relu6/fix_decl.py
cd FINAL_SUBMISSION && bash ../work/q_relu6/mksums.sh | tail -2 && sha256sum -c SHA256SUMS.txt --quiet | head -2; echo ALL_OK