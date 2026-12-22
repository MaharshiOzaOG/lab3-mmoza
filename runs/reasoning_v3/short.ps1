# REASONING v3 short tests (~1 hour). Waits until the v2 tuning window is done (one GPU job at a time).
#   1. unit checks for the v3 reward          2. a 2000-question test set (new folder, nothing overwritten)
#   3. v3 GRPO, 300 steps, lr 5e-5            4. v3 GRPO, 300 steps, lr 2e-5      (dev set only, no test)
$py = ".venv\Scripts\python.exe"
$sft = "checkpoints\reasoning_quick_sft\best_model.pt"

while (-not (Select-String -Path runs\reasoning_v2\tune.log -Pattern "RUN FINISHED" -Quiet)) {
    Write-Output "waiting for the v2 tuning runs to finish ..."; Start-Sleep 30
}

Write-Output "===== v3 unit checks ====="
& $py runs\reasoning_checks\check_reasoning_v3.py
if ($LASTEXITCODE -ne 0) { Write-Output "CHECKS FAILED"; exit 1 }

if (-not (Test-Path output\reasoning_test2k\test.jsonl)) {
    Write-Output "===== 2000-question test set ====="
    & $py scripts\make_reasoning_data.py --n_test 2000 --out output\reasoning_test2k
    & $py -c "a=open('output/reasoning/test.jsonl').read().splitlines(); b=open('output/reasoning_test2k/test.jsonl').read().splitlines(); t1=open('output/reasoning/train.jsonl').read()==open('output/reasoning_test2k/train.jsonl').read(); print('first 500 = old test set:', a==b[:500], '| train identical:', t1)"
}

Write-Output "===== v3 short 1: lr 5e-5 ====="
& $py scripts\train_reasoning_rl_v3.py --ckpt $sft --out checkpoints\reasoning_quick_rl_v3_short1 --steps 300 --eval_every 150 --lr 5e-5 --skip_test
Write-Output "===== v3 short 2: lr 2e-5 ====="
& $py scripts\train_reasoning_rl_v3.py --ckpt $sft --out checkpoints\reasoning_quick_rl_v3_short2 --steps 300 --eval_every 150 --lr 2e-5 --skip_test
Write-Output "V3 SHORT TESTS DONE"
