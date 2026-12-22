# The longer test, new SFT model only: every test question, nine ways to change each one.
# Part 1: the 4,776 fair test questions. Part 2: the 4,640 questions about 200 words never asked in training.
$new = "New SFT|checkpoints\reasoning_sft_fair\step_6000.pt|short"
.venv\Scripts\python.exe scripts\prove_changes.py --models $new --n 99999 --out runs\reasoning_v5\changes_1_fair.json
.venv\Scripts\python.exe scripts\prove_changes.py --models $new --n 99999 --data output\reasoning_fair_new_words\test.jsonl --out runs\reasoning_v5\changes_1_new_words.json
