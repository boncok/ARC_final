cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
FW=FINAL_SUBMISSION/03_firmware/esp32s3_infer
cat > "$FW/.gitignore" <<'EOF'
# managed_components/ chua esp-tflite-micro (dependency theo dependencies.lock),
# KHONG commit theo cach chuan cua ESP-IDF; o day commit san de build lai duoc
# ma khong can mang. Go dong duoi neu muon de idf.py tu tai.
#managed_components/
build/
sdkconfig.old
EOF
git add -f "$FW/managed_components" 2>&1 | tail -2
git add -A -- . ':!CON' 2>&1 | grep -v "ignored\|hint:\|could not open" | tail -1
git -c core.quotepath=false ls-files > /tmp/staged.txt
echo "firmware files tracked: $(grep -c "^FINAL_SUBMISSION/03_firmware/esp32s3_infer/" /tmp/staged.txt)"
echo "total tracked: $(wc -l < /tmp/staged.txt)"
while IFS= read -r f; do [ -f "$f" ] && stat -c "%s" "$f"; done < /tmp/staged.txt | awk '{s+=$1} END {printf "%.1f MB tracked\n", s/1e6}'
git commit -q -m "Firmware: commit managed_components (esp-tflite-micro) de build offline tai lap duoc" 2>&1 | tail -1
git log --oneline | head -1