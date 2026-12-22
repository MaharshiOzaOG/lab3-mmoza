"""QWEN GPU HEADROOM: how much of the 4 GB card does MY 4-bit Qwen3-1.7B use at the FULL 4096-token cap?  (~5 min)

Fills the context: a ~3,500-token prompt (prefill: the biggest attention-score matrices), then generates
until 4096 tokens total. Records the peak GPU memory, and what is left for future additions.

Run:  .venv\\Scripts\\python.exe scripts\\qwen_gpu_headroom.py
Writes: runs\\qwen_gpu_headroom_<time>\\report.txt + RUN_LABEL.txt
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.qwen import MAX_LEN, QwenTokenizer, load_my_qwen_4bit  # noqa: E402

OUT = ROOT / "runs" / f"qwen_gpu_headroom_{datetime.now():%Y%m%d_%H%M%S}"
OUT.mkdir(parents=True)
lines = []


def say(s):
    print(s, flush=True)
    lines.append(s)


GB = 1e9
free0, total = torch.cuda.mem_get_info()
say(f"Card: {total / GB:.2f} GB total, {free0 / GB:.2f} GB free before loading (Windows + CUDA take the rest)")
tok = QwenTokenizer()
model = load_my_qwen_4bit()
weights = torch.cuda.memory_allocated() / GB
say(f"After loading MY 4-bit model: {weights:.2f} GB")

story = "Sam walked to the old mill by the river and counted the stones on the path. " * 220
prompt = tok.chat_prompt(story + "\nHow many words long is a short summary of this? Answer in one line.", think=False)
ids = tok.encode(prompt)[: MAX_LEN - 500]
say(f"Prompt: {len(ids)} tokens, then generate until {MAX_LEN} total")
torch.cuda.reset_peak_memory_stats()
t = time.time()
with torch.no_grad():
    logits, _, past = model(torch.tensor([ids]), past_kvs=None, use_cache=True)
    prefill_peak = torch.cuda.max_memory_allocated() / GB
    n = 0
    while len(ids) + n < MAX_LEN:
        nxt = int(logits[0, -1].argmax())          # greedy, and stop tokens ignored: we want to fill the cache
        logits, _, past = model(torch.tensor([[nxt]]), past_kvs=past, use_cache=True)
        n += 1
peak = torch.cuda.max_memory_allocated() / GB
reserved = torch.cuda.max_memory_reserved() / GB
say(f"Peak during the long prompt (prefill): {prefill_peak:.2f} GB")
say(f"Peak over the whole run ({len(ids) + n} tokens in the cache): {peak:.2f} GB used, {reserved:.2f} GB held by PyTorch")
say(f"Headroom on the card: about {free0 / GB - reserved:.2f} GB still free at the worst moment")
say(f"Time: {time.time() - t:.0f} s for {n} new tokens")
(OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
(OUT / "RUN_LABEL.txt").write_text(
    "What: GPU memory of MY 4-bit Qwen3-1.7B at the full 4096-token cap (RTX 3050 4 GB).\n"
    "Why: Maharshi wants to know how much room is left for future additions (bigger model, LoRA, ...).\n"
    f"Result: weights {weights:.2f} GB, peak {peak:.2f} GB (PyTorch held {reserved:.2f}), free before loading {free0 / GB:.2f} GB, "
    f"headroom ~{free0 / GB - reserved:.2f} GB.\nVerdict: valid memory measurement (text quality not judged here).\n", encoding="utf-8")
print(f"Saved in {OUT}")
