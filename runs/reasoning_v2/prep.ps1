# REASONING v2 prep: unit checks, then the fresh GRPO questions + dev set.
.venv\Scripts\python.exe runs\reasoning_checks\check_reasoning_v2.py
if ($LASTEXITCODE -ne 0) { exit 1 }
.venv\Scripts\python.exe scripts\make_reasoning_rl_data.py
