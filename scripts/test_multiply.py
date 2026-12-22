#!/usr/bin/env python3
r"""MULTIPLY: every test file once, for one model.

  right         the final number is right
  every step    every written step is right too
  lucky         right number, but a wrong step on the way
  new rows      only the test questions with a row (such as 47 x 8) that no training question ever wrote

usage:  .venv\Scripts\python.exe scripts\test_multiply.py --ckpt checkpoints\<folder>\best_model.pt --out runs\multiply_v1\<name>.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.multiply_utils import answer_limit
from src.training.rl.utils import load_jsonl, load_model, score_texts, write_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="output/multiply_v1")
ap.add_argument("--sizes", nargs="+", default=["2x1", "1x2", "2x2", "3x1", "1x3", "3x2", "2x3", "3x3"])
ap.add_argument("--n", type=int, default=1000, help="questions per file")
ap.add_argument("--out", required=True)
a = ap.parse_args()
if Path(a.out).exists():
    sys.exit(f"{a.out} exists. Old results are kept: choose a new --out.")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, _ = load_model(a.ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

files = [(f"{s} {part}", Path(a.data, s, f"{part}.jsonl")) for s in a.sizes for part in ("train_sample", "test", "test_held_out_numbers")]
tests = [(name, load_jsonl(str(f))[: a.n]) for name, f in files]
changes = [q for q in load_jsonl(str(Path(a.data, "test_changes.jsonl"))) if f"{len(str(q['a']))}x{len(str(q['b']))}" in a.sizes]
tests += [(f"change: {kind}", [q for q in changes if q["change"] == kind][: a.n]) for kind in ("swap", "zero_at_end", "digit_plus_1")]
rows = {(q["a"], d) for f in Path(a.data).glob("*/train.jsonl") for q in load_jsonl(str(f)) for d in str(q["b"])}
new_row = lambda q: any((q["a"], d) not in rows for d in str(q["b"]))
results = {}
print(f"{a.ckpt}\n{'test':30s} {'right':>8s} {'every step':>11s} {'lucky':>8s}   (train_sample = seen in training)", flush=True)
for name, data in tests:
    if not data:
        continue
    texts = write_batched(model, tok, data, max_new_tokens=answer_limit(tok, data))
    pairs = [(t, q) for t, q in zip(texts, data) if new_row(q)] if name.endswith(" test") else []
    for title, some in ((name, list(zip(texts, data))), (name + ", new rows", pairs)):
        if some:
            right, steps = score_texts([t for t, _ in some], [q for _, q in some])
            results[title] = {"n": len(some), "right": right, "every_step": steps}
            print(f"{title:30s} {right:8.1%} {steps:11.1%} {right - steps:8.1%}   of {len(some)}", flush=True)
json.dump(results, open(a.out, "w"), indent=1)
print("saved", a.out, "\nDONE")
