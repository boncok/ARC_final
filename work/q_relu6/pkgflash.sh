#!/bin/bash
cd /f/tele/edge-ai-challenge-2026-lan-2/FINAL_VONG_LOAI
export IDF_PATH="F:/tele/edge-ai-challenge-2026-lan-2/_env/esp-idf"
export IDF_TOOLS_PATH="F:/tele/edge-ai-challenge-2026-lan-2/_env/espressif-tools"
nohup powershell -NoProfile -ExecutionPolicy Bypass -File FINAL_SUBMISSION/03_firmware/build_and_flash.ps1 -Mode flash -Port COM6 > work/logs/pkg_flash.log 2>&1 &
echo launched
