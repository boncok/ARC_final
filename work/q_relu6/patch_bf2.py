from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION/03_firmware/build_and_flash.ps1")
s = p.read_text(encoding="utf-8")
old = "Set-Location $Proj"
new = '''# Mot so may chan ghi vao %TEMP% (WinError 5) -> dung thu muc tam trong goi
$TmpDir = Join-Path $Pkg "03_firmware/.tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$env:TEMP = $TmpDir; $env:TMP = $TmpDir; $env:TMPDIR = $TmpDir
Set-Location $Proj'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("patched tmp")
