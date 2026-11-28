$d = "F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\CON"
if (Test-Path -LiteralPath $d) {
  $i = Get-Item -LiteralPath $d -Force
  Write-Output ("attr=" + $i.Attributes + " type=" + $i.GetType().Name)
  if (Test-Path -LiteralPath $d -PathType Container) { Get-ChildItem -LiteralPath $d -Force | Select-Object -First 5 Name } else { Write-Output ("size=" + $i.Length) }
} else { Write-Output "not found" }