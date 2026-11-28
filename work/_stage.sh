cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
printf '\n/.session_*\nmont_*.jpg\n' >> .gitignore
git rm -r --cached -q . 2>/dev/null || git reset -q
git add -A 2>&1 | grep -v "could not open directory 'data/'" | tail -2
git -c core.quotepath=false ls-files > /tmp/staged.txt
echo "count: $(wc -l < /tmp/staged.txt)"
while IFS= read -r f; do [ -f "$f" ] && stat -c "%s %n" "$f"; done < /tmp/staged.txt > /tmp/staged_sizes.txt
awk '{s+=$1; if($1>1000000) big++} END {print s/1e6" MB total, "big" files >1MB"}' /tmp/staged_sizes.txt
sort -rn /tmp/staged_sizes.txt | head -6
echo "=== top dirs"
awk '{split($2,a,"/"); d=(a[2]==""?"(root)":a[1]); s[d]+=$1} END {for(k in s) printf "%8.1f MB  %s\n", s[k]/1e6, k}' /tmp/staged_sizes.txt | sort -rn
