# REASONING: the whole pipeline in one go. Run from the project folder.
# usage:  powershell -File scripts\run_reasoning.ps1 checkpoints\base_quick\best_model.pt reasoning_quick
#   arg 1: base model checkpoint      arg 2: name for the output folders (checkpoints\<name>_sft, _rl and runs\<name>.log)
param([string]$Base = "checkpoints\base_quick\best_model.pt", [string]$Name = "reasoning_quick")
$py = ".venv\Scripts\python.exe"
$log = "runs\$Name.log"

& $py scripts\make_reasoning_data.py                                                     *>&1 | Tee-Object $log
& $py scripts\eval_reasoning.py --ckpt $Base --shots 2                                    *>&1 | Tee-Object $log -Append
& $py scripts\train_reasoning_sft.py --ckpt $Base --out "checkpoints\${Name}_sft"         *>&1 | Tee-Object $log -Append
& $py scripts\train_reasoning_rl.py --ckpt "checkpoints\${Name}_sft\best_model.pt" --out "checkpoints\${Name}_rl" *>&1 | Tee-Object $log -Append
& $py scripts\eval_reasoning.py --ckpt "checkpoints\${Name}_rl\best_model.pt" --n 20 --show 3 *>&1 | Tee-Object $log -Append   # 3 example answers (accuracy here is on 20 questions only)
Write-Output "REASONING DONE" | Tee-Object $log -Append
