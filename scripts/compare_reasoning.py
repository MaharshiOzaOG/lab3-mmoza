#!/usr/bin/env python3
r"""REASONING: compare two checkpoints on the SAME questions, e.g. SFT vs GRPO.

Prints both accuracies, how many questions ONLY one of them gets right, and a McNemar z-score
(a paired test). z above 2 means the difference is very unlikely to be luck.

usage (from the project folder):
  .venv\Scripts\python.exe scripts\compare_reasoning.py --a checkpoints\reasoning_quick_sft\best_model.pt --b checkpoints\reasoning_quick_rl_v3\best_model.pt --data output\reasoning_test2k\test.jsonl
"""
import argparse
import math
import sys

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import load_jsonl, load_model, predict_batched

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="first checkpoint (e.g. SFT)")
ap.add_argument("--b", required=True, help="second checkpoint (e.g. GRPO)")
ap.add_argument("--data", default="output/reasoning_test2k/test.jsonl")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = load_tokenizer(a.tokenizer)
data = load_jsonl(a.data)
right = {}
for name in ["a", "b"]:
    model, _ = load_model(getattr(a, name), dev)
    answers = predict_batched(model, tok, data)
    right[name] = [ans == ex["answer"] for ans, ex in zip(answers, data)]
    print(f"{name}: {getattr(a, name)}  accuracy {sum(right[name]) / len(data):.3f}  ({len(data)} questions)", flush=True)

only_a = sum(ra and not rb for ra, rb in zip(right["a"], right["b"]))
only_b = sum(rb and not ra for ra, rb in zip(right["a"], right["b"]))
z = (only_b - only_a) / math.sqrt(only_b + only_a) if only_a + only_b else 0.0
print(f"only a right: {only_a}   only b right: {only_b}   McNemar z = {z:.2f}  "
      f"({'b is really better' if z > 2 else 'a is really better' if z < -2 else 'difference could be luck'})")
