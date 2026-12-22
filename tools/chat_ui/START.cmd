@echo off
title Chat page
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" "tools\chat_ui\server.py" --open %*
if errorlevel 1 pause
