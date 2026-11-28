from pathlib import Path
P = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION")
Q = chr(96)
f = P / "00_docs/02_TAI_LAP_END_TO_END.md"
s = f.read_text(encoding="utf-8")
marker = "# 5.2 build (và tự copy binary vào 03_firmware/prebuilt)"
assert marker in s
note = (
    "#    - cần IDF_PATH trỏ tới thư mục esp-idf (chứa export.ps1):\n"
    "#        powershell: $env:IDF_PATH='F:/tele/edge-ai-challenge-2026-lan-2/_env/esp-idf'\n"
    "#    - nếu không đặt IDF_TOOLS_PATH, script tự tìm <thư mục cha của IDF_PATH>/espressif-tools\n"
    "#    - script tự dùng python_env có sẵn của IDF nếu máy chưa có python trong PATH,\n"
    "#      và tự đổi %TEMP% sang 03_firmware/.tmp (một số máy chặn ghi %TEMP%)\n"
)
s = s.replace(marker, note + marker, 1)
f.write_text(s, encoding="utf-8")
print("repro doc note added")
