@echo off
set MSYSTEM=
set TERM=
set IDF_TOOLS_PATH=F:\tele\edge-ai-challenge-2026-lan-2\_env\espressif-tools
call F:\tele\edge-ai-challenge-2026-lan-2\_env\esp-idf\export.bat
cd /d F:\tele\edge-ai-challenge-2026-lan-2\FINAL_VONG_LOAI\firmware\baseline
idf.py build
