# Uploads this folder (code + my 4-bit Qwen weights, NOT .venv or the full 3.8 GB weights) to the PRIVATE repo
# messiozark/qwen3-1.7b-4bit-mmoza. Re-run to update. Needs: hf auth login (done once).
$hf = "$PSScriptRoot\.venv\Scripts\hf.exe"
$repo = "messiozark/qwen3-1.7b-4bit-mmoza"
& $hf repos create $repo --private
& $hf upload $repo $PSScriptRoot . --commit-message "Qwen runner: code + 4-bit weights" `
    --exclude ".venv/*" --exclude "models/Qwen3-1.7B/*" --exclude "**/__pycache__/*" --exclude "tools/chat_ui/chats/*" `
    --exclude "runs/qwen_generate_*"
if ($LASTEXITCODE -eq 0) { Write-Host "UPLOAD DONE: https://huggingface.co/$repo" -ForegroundColor Green }
