cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
FW=FINAL_SUBMISSION/03_firmware/esp32s3_infer
echo "== size of nested .git"; du -sh $FW/.git 2>/dev/null
rm -rf "$FW/.git"
git rm --cached -q FINAL_SUBMISSION/03_firmware/esp32s3_infer 2>&1 | head -2
git add -A -- . ':!CON' 2>&1 | grep -v "could not open directory 'data/'\|hint:" | tail -2
git -c core.quotepath=false ls-files > /tmp/staged.txt
wn=$(grep -c "^FINAL_SUBMISSION/03_firmware/esp32s3_infer/" /tmp/staged.txt); echo "firmware files tracked: $wn"
git commit -q -m "Firmware: chuyen esp32s3_infer tu gitlink sang file thuc trong repo (kem source day du de tai lap)" 2>&1 | tail -2
git log --oneline | head -2