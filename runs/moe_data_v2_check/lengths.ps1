# Length check of MoE v2 data vs 512 (read-only, CPU, ~3 min). Output: runs\moe_data_v2_check\lengths.log
Set-Location M:\College\Study\lab3-mmoza_backup_completed_optionals
.venv\Scripts\python.exe -u runs\moe_data_v2_check\check_lengths.py 2>&1 | Tee-Object -FilePath runs\moe_data_v2_check\lengths.log
Write-Host "RUN FINISHED"
