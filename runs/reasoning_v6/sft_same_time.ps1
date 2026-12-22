# Fair comparison for GRPO: the same start model, the same questions and about the same training time (10 minutes), but plain SFT.
.venv\Scripts\python.exe scripts\train_reasoning_sft_v2.py --ckpt checkpoints\reasoning_sft_fair\step_6000.pt `
  --out checkpoints\reasoning_sft_v6_same_time --data output\reasoning_v6_short --steps 2400 --batch 32 --lr 3e-4 --dev_n 1000 --eval_every 1200
# Then the nine change tests on 500 test questions, for the SFT start and the GRPO model.
.venv\Scripts\python.exe scripts\prove_changes.py --models "New SFT|checkpoints\reasoning_sft_fair\step_6000.pt|short" "New SFT + GRPO|checkpoints\reasoning_rl_v6_short1\best_model.pt|short" "SFT + same time SFT|checkpoints\reasoning_sft_v6_same_time\best_model.pt|short" `
  --data output\reasoning_v6_short\test.jsonl --n 500 --out runs\reasoning_v6\changes_1.json
