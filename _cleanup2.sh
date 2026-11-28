cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
cat >> .gitignore <<'EOF'

# Windows device name artifact (do 1 script ghi nham ra file ten "CON" <90 bytes)
/CON
EOF
git add -A -- . ':!CON' 2>&1 | grep -v "could not open directory 'data/'" | tail -2
git status --porcelain 2>/dev/null | grep -v "^ D \." | head -3
git commit -q -m "Don dep: chuyen file nhap tam (.p*.txt, .strip*.js, ...) ra work/_scratch_dotfiles" 2>&1 | tail -2
git log --oneline | head -2