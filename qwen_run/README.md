---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
tags: [qwen3, 4-bit, nf4, bitsandbytes, from-scratch-transformer]
---
# Qwen3-1.7B, 4-bit, on my own transformer code (private)

This is a **4-bit (NF4) copy of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)**. Qwen's Apache-2.0 license is in `models/Qwen3-1.7B-4bit-mine/LICENSE`.
It's made and run by my own transformer code (`src/`), not by Hugging Face transformers.
The same code is on GitHub: MaharshiOzaOG/lab3-mmoza, branch `qwen-runner`, folder `qwen_run/`.

| File | What |
|---|---|
| `models/Qwen3-1.7B-4bit-mine/model_4bit_mine.safetensors` | The 4-bit weights (packed NF4 plus their scales). Embedding and norms are bfloat16. About 1.3 GB. |
| `src/qwen.py` | The loader. `load_my_qwen_4bit_saved()` loads the saved copy, and `load_my_qwen_4bit()` makes the 4-bit version from the full weights. |
| `scripts/qwen_save_4bit.py` | Made the 4-bit file and checked that it gives the same logits as the 4-bit version made at load time (`runs/qwen_save_4bit_*/RUN_LABEL.txt`). |
| `SETUP.cmd`, `RUN_CHAT.cmd`, `RUN_THINKING.cmd`, `RUN_NO_THINKING.cmd` | One setup command and the run commands (Windows, NVIDIA GPU, Python 3.12). |
| `README.html` | The full guide, in dark mode. |

## Get it and run it
```
hf download messiozark/qwen3-1.7b-4bit-mmoza --local-dir qwen_run
qwen_run\SETUP.cmd
qwen_run\RUN_CHAT.cmd
```
