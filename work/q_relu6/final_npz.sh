cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
cd 02_training/eval_out
mv -f real_final_val320.npz real_da4_val320.npz
rm -f real_pkgcheck_val320.npz
ls -l
cd ../..
python - <<'PY'
from pathlib import Path
Q = chr(96)
p = Path("00_docs/README.md")
s = p.read_text(encoding="utf-8")
s = s.replace("real_check_val320.npz", "real_da4_val320.npz")
p.write_text(s, encoding="utf-8")
print("readme npz name ok")
PY
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
bash ../work/q_relu6/mksums.sh | tail -2
shasum -c SHA256SUMS.txt --quiet 2>/dev/null | head -3 || sha256sum -c SHA256SUMS.txt --quiet | head -3
echo VERIFY_DONE
