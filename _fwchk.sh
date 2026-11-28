cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
FW=FINAL_SUBMISSION/03_firmware/esp32s3_infer
echo "== untracked/modified in nested repo:"
git -C "$FW" status --porcelain | head -20
echo "== source repo (firmware/baseline):"
git -C firmware/baseline remote -v | head -2; git -C firmware/baseline log --oneline -1
echo "== does remote ARC have the folder?"
curl -s -o /dev/null -w "main-src: %{http_code}\n" "https://api.github.com/repos/boncok/ARC_final/contents/$FW/main"