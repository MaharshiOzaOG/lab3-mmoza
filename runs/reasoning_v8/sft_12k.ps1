# SFT on counting any word, from the best earlier model. Then every test once.
param([switch]$Resume)
$more = @(); if ($Resume) { $more = @("--resume") }
.venv\Scripts\python.exe scripts\train_reasoning_sft_v2.py --ckpt checkpoints\reasoning_sft_v6_same_time\best_model.pt `
  --out checkpoints\reasoning_sft_v8_12k --data output\reasoning_v8b --steps 12000 --batch 16 --lr 2e-4 --dev_n 500 --eval_every 2000 @more
if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts\test_v8.py --ckpt checkpoints\reasoning_sft_v8_12k\best_model.pt --out runs\reasoning_v8\test_sft_12k.json }
