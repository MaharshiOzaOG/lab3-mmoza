# Does the model really count line by line? Checks SFT, v2 A, v2 B and v3 short 1 (dev set only).
# Waits for the v3 short runs first: one GPU job at a time.
while (-not (Select-String -Path runs\reasoning_v3\short.log -Pattern "RUN FINISHED" -Quiet)) {
    Write-Output "waiting for the v3 short runs to finish ..."; Start-Sleep 30
}
.venv\Scripts\python.exe runs\reasoning_checks\check_real_counting.py --ckpt `
    checkpoints\reasoning_quick_sft\best_model.pt `
    checkpoints\reasoning_quick_rl_v2_tuneA\final_model.pt `
    checkpoints\reasoning_quick_rl_v2_tuneB\final_model.pt `
    checkpoints\reasoning_quick_rl_v3_short1\final_model.pt
