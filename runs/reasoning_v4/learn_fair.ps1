# Can this small model learn to count? More SFT on the FAIR questions, from the old SFT checkpoint (~25 min, dev set only).
$py = ".venv\Scripts\python.exe"
Write-Output "===== v4 unit checks ====="
& $py runs\reasoning_checks\check_reasoning_v4.py
if ($LASTEXITCODE -ne 0) { Write-Output "CHECKS FAILED"; exit 1 }
Write-Output "===== more SFT on the fair questions ====="
& $py runs\reasoning_checks\can_it_learn_to_count.py --out checkpoints\reasoning_sft_fair
Write-Output "LEARN FAIR DONE"
