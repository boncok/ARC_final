cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
PY=F:/tele/edge-ai-challenge-2026-lan-2/_env/venv/Scripts/python.exe
rm -rf 02_training/_work/synth2 02_training/_work/synth3smoke
$PY 02_training/detect/synth2.py --train 6 --val 3 2>&1 | tail -4
sed -e 's/("train", 4000, bgs\[nv:\]), ("val", 400, bgs\[:nv\])/("train", 3, bgs[nv:]), ("val", 2, bgs[:nv])/' -e 's/OUT = ROOT \/ "02_training\/_work\/synth3"/OUT = ROOT \/ "02_training\/_work\/synth3smoke"/' 02_training/detect/synth3.py > 02_training/detect/_smoke_synth3.py
$PY 02_training/detect/_smoke_synth3.py 2>&1 | tail -6
rm -f 02_training/detect/_smoke_synth3.py
echo "--- synth2 outputs:"; ls 02_training/_work/synth2/320x240/images/train 2>/dev/null | head -3; head -2 02_training/_work/synth2/320x240/labels/train/*.txt 2>/dev/null | head -6
echo "--- synth3 outputs:"; ls 02_training/_work/synth3smoke/320x240/images/train 2>/dev/null | head -3
