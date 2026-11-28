cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
FW=FINAL_SUBMISSION/03_firmware/esp32s3_infer
git ls-files -s "$FW" | head -3
echo "== why ignored?"
git check-ignore -v "$FW/main/logic.c" "$FW/CMakeLists.txt" "$FW/managed_components/dependencies.lock" 2>&1 | head -6
echo "== sample of ignored files:"
git status --ignored --porcelain "$FW" 2>/dev/null | grep "^!!" | head -5