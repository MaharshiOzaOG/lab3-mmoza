# Short GRPO v4 test on top of the new SFT model: short and long fair questions. Measures the speed and if the score moves.
.venv\Scripts\python.exe scripts\train_reasoning_rl_v4.py --ckpt checkpoints\reasoning_sft_fair\step_6000.pt `
  --out checkpoints\reasoning_rl_v4_short1 --data output\reasoning_fair output\reasoning_fair_long `
  --steps 100 --batch 32 --G 4 --lr 5e-5 --amp --dev_n 300 --eval_every 50
