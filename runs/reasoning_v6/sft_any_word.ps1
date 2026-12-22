# Continue SFT from the best model so far: the same short stories, but asking about 5,167 different words.
.venv\Scripts\python.exe scripts\train_reasoning_sft_v2.py --ckpt checkpoints\reasoning_sft_v6_same_time\best_model.pt `
  --out checkpoints\reasoning_sft_v7_any_word --data output\reasoning_v7_any_word output\reasoning_v6_short --steps 6000 --batch 32 --lr 3e-4 --dev_n 500 --eval_every 1500
# The handmade stories and new wordings, then the nine change tests on 300 questions about words kept out of all training.
.venv\Scripts\python.exe scripts\test_handmade.py --stories runs\reasoning_v6\handmade_stories.txt --models "SFT any word|checkpoints\reasoning_sft_v7_any_word\best_model.pt"
.venv\Scripts\python.exe scripts\prove_changes.py --models "SFT any word|checkpoints\reasoning_sft_v7_any_word\best_model.pt|short" --data output\reasoning_fair_new_words\test.jsonl --n 300 --out runs\reasoning_v6\changes_new_words_2.json
