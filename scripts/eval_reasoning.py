#!/usr/bin/env python3
r"""REASONING step 4: accuracy on the held-out counting questions.

Prints the trivial baseline (always say the most common answer), then each checkpoint's accuracy.
--shots N puts N solved examples before each question (useful for the base model, which never saw the format).
--show N prints N example answers per checkpoint.

usage:
  .venv\Scripts\python.exe scripts\eval_reasoning.py --ckpt checkpoints\base_quick\best_model.pt --shots 2
  .venv\Scripts\python.exe scripts\eval_reasoning.py --ckpt checkpoints\reasoning_sft\best_model.pt checkpoints\reasoning_rl\best_model.pt
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import evaluate, few_shot_prefix, load_jsonl, load_model, prompt_ids, trivial_baseline

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--show", type=int, default=2)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = load_tokenizer(a.tokenizer)
train = load_jsonl(f"{a.data}/train.jsonl")
test = load_jsonl(f"{a.data}/test.jsonl")[: a.n]
guess, base_acc = trivial_baseline(train, test)
print(f"trivial baseline (always answer {guess}): accuracy {base_acc:.3f}")

prefix = few_shot_prefix(train, a.shots)
for path in a.ckpt:
    model, _ = load_model(path, dev)
    acc, fmt = evaluate(model, tok, test, n=a.n, prefix=prefix)
    print(f"{path} ({a.shots}-shot): accuracy {acc:.3f}  format {fmt:.3f}")
    for ex in test[: a.show]:
        p = prompt_ids(tok, prefix + ex["prompt"])
        out = model.generate(torch.tensor([p], device=dev), 96, do_sample=False)
        print("  Q:", ex["prompt"].strip().splitlines()[-1], " truth:", ex["answer"])
        print("  model:", tok.decode(out[0, len(p):].tolist()).strip()[:200])
