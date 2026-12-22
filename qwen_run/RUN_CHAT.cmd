@echo off
title Qwen chat page
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run SETUP.cmd first & pause & exit /b 1)
echo Loading Qwen3-1.7B (MY code, 4-bit) onto the graphics card, about 3 minutes. The browser opens now.
".venv\Scripts\python.exe" "tools\chat_ui\server.py" --port 8770 --open %*
if errorlevel 1 pause
