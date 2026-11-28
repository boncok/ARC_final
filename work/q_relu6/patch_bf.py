from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION/03_firmware/build_and_flash.ps1")
s = p.read_text(encoding="utf-8")
s = s.replace('''if (-not $IdfPath) { throw "Thieu IDF_PATH (vd: <idf>/esp-idf)" }''',
'''if (-not $IdfPath) { throw "Thieu IDF_PATH (vd: F:\\tele\\edge-ai-challenge-2026-lan-2\\_env\\esp-idf)" }
$IdfPath = $IdfPath.TrimEnd('\\')
if (-not (Test-Path (Join-Path $IdfPath "export.ps1"))) {
  throw "Khong thay export.ps1 trong IDF_PATH='$IdfPath' (phai tro toi thu muc esp-idf chua export.ps1)"
}''')
p.write_text(s, encoding="utf-8")
print("patched")
