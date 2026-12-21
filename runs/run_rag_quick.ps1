Set-Location M:\College\Study\lab3-mmoza_backup_completed_optionals
$host.UI.RawUI.WindowTitle = "RAG SFT + eval (base_quick)"
"=== 1/4  RAG SFT on base_quick (about 5 min) ==="
.venv\Scripts\python.exe -u scripts\train_rag_sft.py --base_checkpoint checkpoints\base_quick\best_model.pt --out checkpoints\rag_sft_quick
"=== 2/4  RAG eval, all 720 test questions ==="
.venv\Scripts\python.exe -u scripts\eval_rag.py --checkpoint checkpoints\rag_sft_quick\best_model.pt --n 0
"=== 3/4  same eval on base model BEFORE SFT (120 questions) ==="
.venv\Scripts\python.exe -u scripts\eval_rag.py --checkpoint checkpoints\base_quick\best_model.pt --n 120 --out runs\rag_eval\base_quick_before_sft.json
"=== 4/4  one question, every step shown ==="
.venv\Scripts\python.exe -u scripts\eval_rag.py --checkpoint checkpoints\rag_sft_quick\best_model.pt --ask "Where does Sue Birch live?"
"RAG DONE" | Out-File runs\rag_quick_done.txt
"RAG DONE"
