from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
Q = chr(96)
NEW = "ea1fb70056fce86dd4be6488d94dbcc77bcb2a99bd049339fb3cd178f6b034e0"
BL = "8feeee13b6aa4d52b42d7d04191d4995dae01da523a43265c5bb66b2aa95b853"
PT = "fd8026bff850ca0dee41c41305160317fffe604dda30a9bd5a701ac82d96fa17"

f = P / "03_firmware/README.md"
s = f.read_text(encoding="utf-8")
block = (
    "## Binary có sẵn (prebuilt/)\n\n"
    "| File | Bytes | SHA-256 |\n|---|---|---|\n"
    f"| {Q}esp32s3_infer.bin{Q} | 1.632.416 | {Q}{NEW}{Q} |\n"
    f"| {Q}bootloader.bin{Q} | – | {Q}{BL}{Q} |\n"
    f"| {Q}partition-table.bin{Q} | – | {Q}{PT}{Q} |\n\n"
    f"{Q}prebuilt/esp32s3_infer.bin{Q} **chính là** bản đang chạy trên board (đã nạp qua COM6, boot log ở dưới). "
    f"Build lại từ {Q}esp32s3_infer/{Q} cho ra binary **cùng dung lượng, cùng hành vi** nhưng hash có thể khác "
    "vì build của ESP-IDF không tái lập bit-exact (metadata thời điểm build).\n\n"
    "## Build / nạp"
)
assert "## Build / nạp" in s
s = s.replace("## Build / nạp", block, 1)
f.write_text(s, encoding="utf-8")

f = P / "00_docs/README.md"
s = f.read_text(encoding="utf-8")
old = f"| Firmware | {Q}03_firmware/prebuilt/esp32s3_infer.bin{Q} (1.632.416 B), đã nạp và chạy trên board |"
new = (f"| Firmware | {Q}03_firmware/prebuilt/esp32s3_infer.bin{Q} (1.632.416 B, sha256 {Q}{NEW[:16]}…{Q}), "
       "build từ source trong bộ nộp, đã nạp và boot trên board |")
assert old in s, "README row not found"
s = s.replace(old, new, 1)
f.write_text(s, encoding="utf-8")

f = P / "00_docs/01_KHAI_BAO_MO_HINH_PRETRAINED.md"
s = f.read_text(encoding="utf-8")
old = f"| {Q}03_firmware/prebuilt/esp32s3_infer.bin{Q} | firmware đã build và đã nạp lên board | 1.632.416 B |"
new = old[:-2] + f"(sha256 {Q}{NEW}{Q}) |"
assert old in s, "khai bao row not found"
s = s.replace(old, new, 1)
f.write_text(s, encoding="utf-8")
print("docs updated")
