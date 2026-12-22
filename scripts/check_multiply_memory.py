#!/usr/bin/env python3
r"""MULTIPLY: do the longest questions (3x3) fit on the 4 GB card? 100 training steps, then one dev check. Saves nothing.

Windows does not stop when the card is full: it uses slow computer memory instead. So this script sets a hard limit
and stops with a clear message. It ends with exit code 1 when it does not fit.

usage:  .venv\Scripts\python.exe scripts\check_multiply_memory.py --ckpt checkpoints\reasoning_sft_v6_same_time\best_model.pt
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.multiply_utils import answer_limit
from src.training.rl.utils import load_jsonl, load_model, prompt_ids, write_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="output/multiply_v1/3x3")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--limit_gb", type=float, default=3.5)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cuda = dev.type == "cuda"
if cuda:
    free, size = (x / 2 ** 30 for x in torch.cuda.mem_get_info())
    print(f"graphics card: {free:.1f} of {size:.1f} GB free", flush=True)
    if free < a.limit_gb - 0.3:
        sys.exit("DOES NOT FIT: another program is using the graphics card. Close it and start again.")
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.limit_gb / size))

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
rows = [prompt_ids(tok, q["prompt"]) + tok.encode(q["completion"], add_special_tokens=False) + [tok.eos_token_id]
        for q in load_jsonl(f"{a.data}/train.jsonl")[: a.batch * a.steps]]
rows.sort(key=len, reverse=True)                                  # the longest questions first: the hardest case
try:
    model, _ = load_model(a.ckpt, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler(dev.type, enabled=cuda)
    model.train()
    t0 = time.time()
    for step in range(a.steps):
        chunk = [rows[(step * a.batch + i) % len(rows)] for i in range(a.batch)]
        ids = torch.zeros(a.batch, len(chunk[0]) if step * a.batch < len(rows) else max(map(len, chunk)), dtype=torch.long)
        for g, row in enumerate(chunk):
            ids[g, : len(row)] = torch.tensor(row)
        ids = ids.to(dev)
        with torch.autocast(dev.type, enabled=cuda):
            loss = F.cross_entropy(model(ids[:, :-1])[0].flatten(0, 1).float(), ids[:, 1:].flatten(), ignore_index=0)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if step == 0 or (step + 1) % 25 == 0:
            print(f"step {step + 1:3d}  loss {loss.item():.2f}", flush=True)
    speed = a.steps / (time.time() - t0)
    data = load_jsonl(f"{a.data}/dev.jsonl")
    write_batched(model, tok, data, max_new_tokens=answer_limit(tok, data))
except torch.OutOfMemoryError:
    sys.exit(f"DOES NOT FIT: 3x3 with batch {a.batch} needs more than {a.limit_gb} GB. The training was NOT started.")
used = torch.cuda.max_memory_reserved() / 2 ** 30 if cuda else 0
print(f"IT FITS: at most {used:.2f} GB used, {speed:.1f} steps per second on the longest questions")
