# The longer SFT, from the new SFT model: 3 to 8 lines, answers 0 to 5, half of the answers of 2 or more have two copies in one line.
.venv\Scripts\python.exe scripts\train_reasoning_sft_v2.py --ckpt checkpoints\reasoning_sft_fair\step_6000.pt `
  --out checkpoints\reasoning_sft_v6 --data output\reasoning_v6_short output\reasoning_v6_long output\reasoning_fair `
  --steps 12000 --batch 32 --lr 3e-4 --dev_n 300 --eval_every 1000
