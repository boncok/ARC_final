#!/bin/bash
cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI/FINAL_SUBMISSION
rm -f SHA256SUMS.txt
find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
wc -l SHA256SUMS.txt
ls -l SHA256SUMS.txt
sha256sum SHA256SUMS.txt
