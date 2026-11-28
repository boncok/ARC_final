# Build firmware ESP32-S3 cho model int16_v2b.
# MSYSTEM phai bi xoa truoc khi goi export.ps1 / idf_tools.py (idf_tools.py tu choi MSys).
# Chay: powershell -NoProfile -ExecutionPolicy Bypass -File firmware/build_fw.ps1
Remove-Item Env:MSYSTEM -ErrorAction SilentlyContinue
Remove-Item Env:MSYSTEM_PREFIX -ErrorAction SilentlyContinue
$env:IDF_TOOLS_PATH = "F:\tele\edge-ai-challenge-2026-lan-2\_env\espressif-tools"
$env:PATH = "F:\tele\edge-ai-challenge-2026-lan-2\_env\python\cpython-3.12.16-windows-x86_64-none;" + $env:PATH
# C:\Users\Admin\AppData\Local\Temp tu choi ghi (permission denied) -> doi TMP sang F:
$tmp = "F:\tele\edge-ai-challenge-2026-lan-2\_env\tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
. F:\tele\edge-ai-challenge-2026-lan-2\_env\esp-idf\export.ps1
Set-Location F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\firmware\baseline
if (-not (Test-Path sdkconfig)) {
    idf.py set-target esp32s3
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
idf.py build
exit $LASTEXITCODE