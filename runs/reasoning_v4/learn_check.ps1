# Before GRPO v4 (~30 min, dev set only):
#   1. does the SFT model count, or guess the number from the word?     2. can this small model learn to count at all?
$py = ".venv\Scripts\python.exe"

Write-Output "===== 1. counting or guessing? ====="
& $py runs\reasoning_checks\check_word_guess.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt checkpoints\reasoning_quick_rl_v3_short2\final_model.pt

Write-Output "===== 2. can it learn to count? (more SFT, 6000 steps) ====="
& $py runs\reasoning_checks\can_it_learn_to_count.py --out checkpoints\reasoning_more_sft_control
Write-Output "LEARN CHECK DONE"
