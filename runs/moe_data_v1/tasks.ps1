# Build the three new task sets at the same time (CPU only), then check them. No training.
$jobs = "where","who","wordmath" | ForEach-Object { Start-Job -ArgumentList $_,$PWD -ScriptBlock { param($t,$d) Set-Location $d; & .venv\Scripts\python.exe scripts\make_task_questions.py --task $t --out "output\task_$($t)_v1" 2>&1 } }
$jobs | Wait-Job | Receive-Job
.venv\Scripts\python.exe runs\reasoning_checks\check_tasks.py output\task_where_v1 output\task_who_v1 output\task_wordmath_v1
