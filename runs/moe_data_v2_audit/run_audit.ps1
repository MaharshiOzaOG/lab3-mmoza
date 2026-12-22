# Independent audit of MoE data v2 (read-only, CPU, ~15 min). Logs in runs\moe_data_v2_audit\
Set-Location M:\College\Study\lab3-mmoza_backup_completed_optionals
Write-Host "Part 1/2: builder's checker on v1 (break test, must FAIL)"
.venv\Scripts\python.exe -u runs\moe_data_v2_audit\builder_checker_on_v1.py 2>&1 | Tee-Object -FilePath runs\moe_data_v2_audit\builder_checker_on_v1.log
Write-Host "Part 2/2: my own audit of v2"
.venv\Scripts\python.exe -u runs\moe_data_v2_audit\audit.py 2>&1 | Tee-Object -FilePath runs\moe_data_v2_audit\audit.log
Write-Host "RUN FINISHED"
