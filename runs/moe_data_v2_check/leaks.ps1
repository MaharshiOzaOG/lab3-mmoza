# Leak and held-out check of MoE v2 data (read-only, CPU, ~4 min). Output: runs\moe_data_v2_check\leaks.log
Set-Location M:\College\Study\lab3-mmoza_backup_completed_optionals
.venv\Scripts\python.exe -u runs\moe_data_v2_check\check_leaks.py 2>&1 | Tee-Object -FilePath runs\moe_data_v2_check\leaks.log
Write-Host "RUN FINISHED"
