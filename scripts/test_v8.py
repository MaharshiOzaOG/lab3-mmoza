#!/usr/bin/env python3
r"""REASONING v8: every test file once, for one model.

  right         the final number is right
  every step    the count on every line is right too
  two in a line only the questions where some line has the word 2 or more times (here "yes or no per line" always fails)

usage:  .venv\Scripts\python.exe scripts\test_v8.py --ckpt checkpoints\reasoning_sft_v8\best_model.pt --out runs\reasoning_v8\test_sft.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import load_jsonl, load_model, score_texts, write_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="output/reasoning_v8b")
ap.add_argument("--n", type=int, default=1000, help="questions per test file")
ap.add_argument("--out", required=True)
a = ap.parse_args()
if Path(a.out).exists():
    sys.exit(f"{a.out} exists. Old results are kept: choose a new --out.")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, _ = load_model(a.ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
double = lambda ex: any(int(c) >= 2 for c in re.findall(r"has (\d+)", ex["completion"]))
results = {}
print(f"{a.ckpt}\n{'test':20s} {'right':>8s} {'every step':>11s} {'two in a line':>14s}   (guessing: 25%)", flush=True)
for f in sorted(Path(a.data).glob("test_*.jsonl")):
    data = load_jsonl(str(f))[: a.n]
    texts = write_batched(model, tok, data)
    right, steps = score_texts(texts, data)
    pairs = [(t, ex) for t, ex in zip(texts, data) if double(ex)]
    two = score_texts([t for t, _ in pairs], [ex for _, ex in pairs])[0] if pairs else 0.0
    results[f.stem] = {"n": len(data), "right": right, "every_step": steps, "two_in_a_line": two, "n_two": len(pairs)}
    print(f"{f.stem[5:]:20s} {right:8.1%} {steps:11.1%} {two:14.1%}   of {len(data)}, {len(pairs)}", flush=True)
json.dump(results, open(a.out, "w"), indent=1)
print("saved", a.out, "\nDONE")
