# MoE speed test (GPU, ~5 min, nothing kept). Output: runs\moe_step1\speed_test.csv + speed_test.log
Set-Location M:\College\Study\lab3-mmoza_backup_completed_optionals
.venv\Scripts\python.exe -u scripts\moe\speed_test.py 2>&1 | Tee-Object -FilePath runs\moe_step1\speed_test.log
Write-Host "RUN FINISHED"
