# The proof on the first SFT model and on the new SFT model (more SFT, on the fair questions).
.venv\Scripts\python.exe scripts\prove_reasoning.py `
  --models "Old SFT|checkpoints\reasoning_quick_sft\best_model.pt|short" "New SFT|checkpoints\reasoning_sft_fair\step_6000.pt|short" `
  --n 1000 --n_changed 400 --out runs\reasoning_v5\proof_1.json
