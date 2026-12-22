# Installs the Hugging Face tools into THIS folder's .venv and downloads Qwen3-1.7B into models\Qwen3-1.7B.
$ErrorActionPreference = "Stop"
Set-Location "M:\College\Study\lab3-mmoza_qwen"
Write-Host "== Step 2: install transformers, accelerate, bitsandbytes (this folder's .venv only)"
.venv\Scripts\python.exe -m pip install "transformers>=4.51" accelerate bitsandbytes safetensors
Write-Host "== Step 3: download Qwen3-1.7B (~4 GB)"
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; p=snapshot_download('Qwen/Qwen3-1.7B', local_dir='models/Qwen3-1.7B'); print('saved to', p)"
Write-Host "SETUP DONE"
