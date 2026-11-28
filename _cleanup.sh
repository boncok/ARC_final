cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
mkdir -p work/_scratch_dotfiles
mv .f1.txt .f2.txt .f3.txt .m.js .out.txt .p1.txt .p2.txt .p3.txt .p4.txt .p5.txt .s2dbg.txt .s2dbg2.txt .strip*.js work/_scratch_dotfiles/ 2>/dev/null
rmdir tmp1oxf06k6idf_11192 tmp67cbz4_oidf_2184 tmpc228trh5idf_5352 tmpigm57oagidf_7880 tmpiq6r_9n8idf_6128 tmpjmt1j806idf_7796 tmpmup3arowidf_10484 tmpuddf1m8jidf_17988 tmpzhahpafsidf_17388 2>/dev/null
rm -f work/_push.ps1 work/_push.log work/_push2.log work/_readcred.ps1 work/_stage.sh work/_commit.sh
git add -A 2>&1 | grep -v "could not open directory 'data/'" | tail -2
git commit -q -m "Don dep: chuyen file nhap tam (.p*.txt, .strip*.js, ...) ra work/_scratch_dotfiles" 2>&1 | tail -2
git log --oneline | head -3
echo "=== tracked dotfiles now:"; git ls-files | grep -cE "^\.(f|p|s|m|o|strip)" || true