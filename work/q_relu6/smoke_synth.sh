cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
$PY 02_training/detect/synth2.py --train 5 --val 5 2>&1 | tail -4
sed -e 's/("train", 4000, bgs\[nv:\]), ("val", 400, bgs\[:nv\])/("train", 3, bgs[nv:]), ("val", 2, bgs[:nv])/' -e 's/OUT = ROOT \/ "02_training\/_work\/synth3"/OUT = ROOT \/ "02_training\/_work\/synth3smoke"/' 02_training/detect/synth3.py > 02_training/detect/_smoke_synth3.py
grep -n '"train", 3' 02_training/detect/_smoke_synth3.py | head -2
$PY 02_training/detect/_smoke_synth3.py 2>&1 | tail -5
rm -f 02_training/detect/_smoke_synth3.py
ls 02_training/_work/synth2/320x240/images/train | head -3
ls 02_training/_work/synth3smoke/320x240/images/train 2>/dev/null | head -3
