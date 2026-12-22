@echo off
title Qwen thinking OFF
cd /d "%~dp0"
set "Q=%~1"
if "%Q%"=="" set /p Q=Question: 
".venv\Scripts\python.exe" scripts\qwen_generate.py --backend mine4bit --no-think --question "%Q%"
pause
