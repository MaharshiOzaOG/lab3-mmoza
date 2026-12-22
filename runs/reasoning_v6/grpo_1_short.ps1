# GRPO on top of the new SFT model, only short stories (3 to 5 lines), half of the answers 2 and 3 have the word twice in one line.
.venv\Scripts\python.exe scripts\train_reasoning_rl_v4.py --ckpt checkpoints\reasoning_sft_fair\step_6000.pt `
  --out checkpoints\reasoning_rl_v6_short1 --data output\reasoning_v6_short `
  --steps 200 --batch 32 --G 4 --lr 5e-5 --amp --dev_n 1000 --eval_every 100
