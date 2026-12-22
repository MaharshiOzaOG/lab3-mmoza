r"""REASONING: why did GRPO not help? Short GPU check on a checkpoint (~3 min).

For 100 test questions it measures:
  greedy accuracy, sampled accuracy (temperature T), pass@G (at least 1 of G samples right),
  and how many groups have MIXED rewards (only those give GRPO a learning signal).
It also sorts the greedy mistakes: wrong count on a line, wrong running total, or wrong final copy.

run from the project folder:
  .venv\Scripts\python.exe runs\reasoning_checks\diagnose_grpo.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt
"""
import argparse
import re
import sys
from collections import Counter

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout
from src.training.rl.utils import load_jsonl, load_model, prompt_ids

STEP = re.compile(r"line (\d+) has (\d+), total (\d+)\.")

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--G", type=int, default=16)
ap.add_argument("--T", type=float, default=1.0)
a = ap.parse_args()
dev = torch.device("cuda")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, _ = load_model(a.ckpt, dev)
test = load_jsonl("output/reasoning/test.jsonl")[: a.n]

greedy_right, sample_right, pass_g, mixed = 0, 0, 0, 0
mistakes = Counter()
for ex in test:
    p = prompt_ids(tok, ex["prompt"])
    out = model.generate(torch.tensor([p], device=dev), 96, do_sample=False)
    text = tok.decode(out[0, len(p):].tolist())
    ok = reward(text, ex["answer"]) >= 1.0
    greedy_right += ok
    if not ok:  # which step went wrong first?
        gold = STEP.findall(ex["completion"])
        got = STEP.findall(text)
        kind = "other"
        for g, s in zip(gold, got):
            if g[1] != s[1]:
                kind = "line count"
                break
            if g[2] != s[2]:
                kind = "running total"
                break
        else:
            if len(got) != len(gold):
                kind = "number of lines"
            else:
                kind = "final copy"
        mistakes[kind] += 1

    seqs, mask = rollout(model, p, G=a.G, temperature=a.T, eos_id=tok.eos_token_id)
    texts = [tok.decode(s[len(p):][m.bool()].tolist()) for s, m in zip(seqs, mask)]
    r = [reward(t, ex["answer"]) >= 1.0 for t in texts]
    sample_right += sum(r) / len(r)
    pass_g += any(r)
    mixed += 0 < sum(r) < len(r)

n = len(test)
print(f"greedy accuracy {greedy_right / n:.3f}")
print(f"sampled accuracy (T={a.T}) {sample_right / n:.3f}   pass@{a.G} {pass_g / n:.3f}")
print(f"groups with mixed rewards (learning signal): {mixed / n:.3f}")
print("greedy mistakes, first wrong step:", dict(mistakes))
