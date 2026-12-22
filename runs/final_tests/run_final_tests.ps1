# FINAL TESTS on the quick base model and its RAG / reasoning fine-tunes. About 10 minutes.
# Run from the backup folder:  powershell -ExecutionPolicy Bypass -File runs\final_tests\run_final_tests.ps1
$py = ".venv\Scripts\python.exe"
$out = "runs\final_tests"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "=== 1. Unit tests (pytest) ===" -ForegroundColor Cyan
& $py -m pytest -q tests *>&1 | Tee-Object "$out\pytest.txt"

Write-Host "=== 2. Feature, RAG and reasoning checks ===" -ForegroundColor Cyan
"" | Set-Content "$out\checks.txt"
foreach ($c in @("runs\feature_checks\check_02.py","runs\feature_checks\check_03.py","runs\feature_checks\check_04.py",
                 "runs\feature_checks\check_05.py","runs\feature_checks\check_06.py","runs\feature_checks\check_07.py",
                 "runs\rag_checks\check_rag.py","runs\reasoning_checks\check_reasoning.py")) {
    "----- $c -----" | Tee-Object "$out\checks.txt" -Append
    & $py $c *>&1 | Select-Object -Last 6 | Tee-Object "$out\checks.txt" -Append
    "exit code: $LASTEXITCODE" | Tee-Object "$out\checks.txt" -Append
}

Write-Host "=== 3. Story generation (base model) ===" -ForegroundColor Cyan
& $py scripts\test_generation.py --checkpoint checkpoints\base_quick\best_model.pt --out "$out\generation.json" *>&1 | Tee-Object "$out\generation.txt"

Write-Host "=== 4. RAG questions ===" -ForegroundColor Cyan
$rag = "checkpoints\rag_sft_quick\best_model.pt"
& $py scripts\eval_rag.py --checkpoint $rag --ask "Where does Sue Birch live?"                                   *>&1 | Tee-Object "$out\rag_asks.txt"
& $py scripts\eval_rag.py --checkpoint $rag --doc "$out\my_document.txt" --ask "What is the name of Ravi Moon's pet?" *>&1 | Tee-Object "$out\rag_asks.txt" -Append
& $py scripts\eval_rag.py --checkpoint $rag --doc "$out\my_document.txt" --ask "What does Ella Stone like to eat?"     *>&1 | Tee-Object "$out\rag_asks.txt" -Append
& $py scripts\eval_rag.py --checkpoint $rag --doc "$out\my_document.txt" --ask "Where does Max Fern live?"             *>&1 | Tee-Object "$out\rag_asks.txt" -Append
& $py scripts\eval_rag.py --checkpoint $rag --doc "$out\my_document.txt" --ask "What is the name of Max Fern's pet?"   *>&1 | Tee-Object "$out\rag_asks.txt" -Append

Write-Host "=== 5. Reasoning (500 held-out questions: base, SFT, GRPO) ===" -ForegroundColor Cyan
& $py scripts\eval_reasoning.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt checkpoints\reasoning_quick_rl\best_model.pt --n 500 --show 4 *>&1 | Tee-Object "$out\reasoning.txt"

"FINAL TESTS DONE" | Tee-Object "$out\done.txt"
Write-Host "FINAL TESTS DONE - you can close this window." -ForegroundColor Green
