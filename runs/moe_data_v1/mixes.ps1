# Build the task mixes, the fine-tuning mix and the base text (CPU only), then pack the base text into tokens. No training.
.venv\Scripts\python.exe scripts\make_moe_mixes.py
if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts\prepare_packed_dataset.py --input_path output\moe_base_mix_v1\base_text.jsonl --tokenizer_path assets\tokenizers\english_bytebpe_8k.json --output_dir output\packed\moe_base_mix_v1 --max_seq_len 512 }
