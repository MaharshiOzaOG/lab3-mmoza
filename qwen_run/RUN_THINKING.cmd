@echo off
title Qwen thinking ON
cd /d "%~dp0"
set "Q=%~1"
if "%Q%"=="" set /p Q=Question: 
".venv\Scripts\python.exe" scripts\qwen_generate.py --backend mine4bit --question "%Q%"
pause
