@echo off
title Qwen runner SETUP
cd /d "%~dp0"
echo == Step 1: make .venv (Python 3.12)
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || (echo FAILED: Python 3.12 not found. Install it from python.org & pause & exit /b 1)
) else (
    echo .venv already there
)
echo == Step 2: install requirements.txt (torch with CUDA is ~2.5 GB the first time)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo == Step 3 and 4: Qwen weights and GPU check
".venv\Scripts\python.exe" setup_check.py || goto fail
echo.
echo SETUP DONE. Start the chat page with RUN_CHAT.cmd
pause
exit /b 0
:fail
echo SETUP FAILED (see the message above)
pause
exit /b 1
