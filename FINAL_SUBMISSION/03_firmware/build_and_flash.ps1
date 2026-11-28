<#
  Build + nap firmware ESP32-S3 (board N16R8).
    powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode build
    powershell -NoProfile -ExecutionPolicy Bypass -File 03_firmware/build_and_flash.ps1 -Mode flash -Port COM6
  Yeu cau: ESP-IDF v5.2 (dat bien IDF_PATH hoac IDF_TOOLS_PATH + export.ps1 cua IDF).
#>
param(
  [ValidateSet("build", "flash", "build-flash")] [string]$Mode = "build",
  [string]$Port = "COM6",
  [string]$IdfPath = $env:IDF_PATH,
  [string]$IdfToolsPath = $env:IDF_TOOLS_PATH
)
$ErrorActionPreference = "Stop"
$Pkg = Resolve-Path (Join-Path $PSScriptRoot "..")
$Proj = Join-Path $Pkg "03_firmware/esp32s3_infer"
if (-not $IdfPath) { throw "Thieu IDF_PATH (vd: F:\tele\edge-ai-challenge-2026-lan-2\_env\esp-idf)" }
$IdfPath = $IdfPath.TrimEnd('\')
if (-not (Test-Path (Join-Path $IdfPath "export.ps1"))) {
  throw "Khong thay export.ps1 trong IDF_PATH='$IdfPath' (phai tro toi thu muc esp-idf chua export.ps1)"
}
if (-not $IdfToolsPath) {
  $cand = Join-Path (Split-Path $IdfPath -Parent) "espressif-tools"
  if (Test-Path $cand) { $IdfToolsPath = $cand }
}
if ($IdfToolsPath) {
  $env:IDF_TOOLS_PATH = $IdfToolsPath
  # export.ps1 can mot python de cau hinh PATH; neu may chua co python thi dung env co san cua IDF
  $pyEnv = Get-ChildItem (Join-Path $IdfToolsPath "python_env") -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($pyEnv) { $env:PATH = (Join-Path $pyEnv.FullName "Scripts") + ";" + $env:PATH }
}
Remove-Item Env:MSYSTEM -ErrorAction SilentlyContinue
Remove-Item Env:MSYSTEM_PREFIX -ErrorAction SilentlyContinue
. (Join-Path $IdfPath "export.ps1")
# Mot so may chan ghi vao %TEMP% (WinError 5) -> dung thu muc tam trong goi
$TmpDir = Join-Path $Pkg "03_firmware/.tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$env:TEMP = $TmpDir; $env:TMP = $TmpDir; $env:TMPDIR = $TmpDir
Set-Location $Proj
if ($Mode -ne "flash") {
  idf.py build
  if ($LASTEXITCODE -ne 0) { throw "build FAILED" }
  Copy-Item "build/esp32s3_infer.bin" (Join-Path $Pkg "03_firmware/prebuilt/") -Force
  Copy-Item "build/bootloader/bootloader.bin" (Join-Path $Pkg "03_firmware/prebuilt/") -Force
  Copy-Item "build/partition_table/partition-table.bin" (Join-Path $Pkg "03_firmware/prebuilt/") -Force
  Write-Host "== build OK -> 03_firmware/prebuilt =="
}
if ($Mode -ne "build") {
  idf.py -p $Port flash
  if ($LASTEXITCODE -ne 0) { throw "flash FAILED" }
  Write-Host "== flash OK tren $Port =="
}
exit 0
