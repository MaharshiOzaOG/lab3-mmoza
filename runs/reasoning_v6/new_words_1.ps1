# The two best models on 300 questions about words never asked in any training.
.venv\Scripts\python.exe scripts\prove_changes.py --models "SFT + same time SFT|checkpoints\reasoning_sft_v6_same_time\best_model.pt|short" "New SFT + GRPO|checkpoints\reasoning_rl_v6_short1\best_model.pt|short" --data output\reasoning_fair_new_words\test.jsonl --n 300 --out runs\reasoning_v6\changes_new_words_1.json
