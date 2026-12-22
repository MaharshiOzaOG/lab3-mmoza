# Handmade stories from none of the data files, then the same questions in new words.
.venv\Scripts\python.exe scripts\test_handmade.py --stories runs\reasoning_v6\handmade_stories.txt --models "New SFT|checkpoints\reasoning_sft_fair\step_6000.pt" "New SFT + GRPO|checkpoints\reasoning_rl_v6_short1\best_model.pt" "SFT + same time SFT|checkpoints\reasoning_sft_v6_same_time\best_model.pt"
