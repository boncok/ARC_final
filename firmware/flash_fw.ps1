# Nap firmware vao ESP32-S3 qua COM6 (board kit N16R8).
# Chay: powershell -NoProfile -ExecutionPolicy Bypass -File firmware/flash_fw.ps1
Remove-Item Env:MSYSTEM -ErrorAction SilentlyContinue
Remove-Item Env:MSYSTEM_PREFIX -ErrorAction SilentlyContinue
$env:IDF_TOOLS_PATH = "F:\tele\edge-ai-challenge-2026-lan-2\_env\espressif-tools"
$env:PATH = "F:\tele\edge-ai-challenge-2026-lan-2\_env\python\cpython-3.12.16-windows-x86_64-none;" + $env:PATH
$tmp = "F:\tele\edge-ai-challenge-2026-lan-2\_env\tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
. F:\tele\edge-ai-challenge-2026-lan-2\_env\esp-idf\export.ps1
Set-Location F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\firmware\baseline
idf.py -p COM6 flash
exit $LASTEXITCODE