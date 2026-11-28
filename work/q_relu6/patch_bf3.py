from pathlib import Path
p = Path(r"F:/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION/03_firmware/build_and_flash.ps1")
s = p.read_text(encoding="utf-8")
old = '''if ($IdfToolsPath) { $env:IDF_TOOLS_PATH = $IdfToolsPath }'''
new = '''if (-not $IdfToolsPath) {
  $cand = Join-Path (Split-Path $IdfPath -Parent) "espressif-tools"
  if (Test-Path $cand) { $IdfToolsPath = $cand }
}
if ($IdfToolsPath) {
  $env:IDF_TOOLS_PATH = $IdfToolsPath
  # export.ps1 can mot python de cau hinh PATH; neu may chua co python thi dung env co san cua IDF
  $pyEnv = Get-ChildItem (Join-Path $IdfToolsPath "python_env") -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($pyEnv) { $env:PATH = (Join-Path $pyEnv.FullName "Scripts") + ";" + $env:PATH }
}'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("patched python env")
