@echo off
rem Cai toolchain ESP-IDF v5.2.6 cho esp32s3 + python env ( chay sau khi da move tools ve F: )
rem MSYSTEM phai xoa: idf_tools.py tu choi MSys. Python standalone (khong phai venv) de tao python_env.
set MSYSTEM=
set IDF_TOOLS_PATH=F:\tele\edge-ai-challenge-2026-lan-2\_env\espressif-tools
set PATH=F:\tele\edge-ai-challenge-2026-lan-2\_env\python\cpython-3.12.16-windows-x86_64-none;%PATH%
cd /d F:\tele\edge-ai-challenge-2026-lan-2\_env\esp-idf
F:\tele\edge-ai-challenge-2026-lan-2\_env\python\cpython-3.12.16-windows-x86_64-none\python.exe tools\idf_tools.py install --targets=esp32s3
if errorlevel 1 exit /b 1
F:\tele\edge-ai-challenge-2026-lan-2\_env\python\cpython-3.12.16-windows-x86_64-none\python.exe tools\idf_tools.py install-python-env
exit /b %errorlevel%