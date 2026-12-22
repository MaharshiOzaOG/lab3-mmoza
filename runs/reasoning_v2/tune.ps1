# REASONING v2 tuning: 3 short GRPO runs (200 steps each, ~15 min each), dev set only (no test).
#   A: lr 1e-4, final-answer + per-step reward (weights 1 and 1)
#   B: lr 1e-4, per-step reward stronger (final-answer weight 0.25)
#   C: lr 1e-4, final-answer reward only (like v1), to compare
$py = ".venv\Scripts\python.exe"
$sft = "checkpoints\reasoning_quick_sft\best_model.pt"
$common = @("--steps", "200", "--eval_every", "100", "--lr", "1e-4", "--dev_file", "dev1000.jsonl", "--skip_test")

if (-not (Test-Path "output\reasoning\dev1000.jsonl")) { & $py scripts\make_reasoning_rl_data.py --big_dev 1000 }

Write-Output "===== RUN A: final-answer + per-step reward ====="
& $py scripts\train_reasoning_rl_v2.py --ckpt $sft --out checkpoints\reasoning_quick_rl_v2_tuneA @common --w_outcome 1.0 --w_step 1.0
Write-Output "===== RUN B: per-step reward stronger ====="
& $py scripts\train_reasoning_rl_v2.py --ckpt $sft --out checkpoints\reasoning_quick_rl_v2_tuneB @common --w_outcome 0.25 --w_step 1.0
Write-Output "===== RUN C: final-answer reward only (like v1) ====="
& $py scripts\train_reasoning_rl_v2.py --ckpt $sft --out checkpoints\reasoning_quick_rl_v2_tuneC @common --w_outcome 1.0 --w_step 0.0
Write-Output "TUNING DONE"
