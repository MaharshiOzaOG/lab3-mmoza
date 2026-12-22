#!/usr/bin/env python3
r"""REASONING step 3: GRPO. Reinforcement learning from the SFT checkpoint, no labels for the trace.

Each step, for a few questions:
  1. try:     sample G answers to the same question
  2. grade:   the checker gives each answer a reward (right number + right format)
  3. score:   log prob of each answer under the model and under a frozen copy (the reference)
  4. compare: answers better than the group average get pushed up, worse get pushed down

usage:
  .venv\Scripts\python.exe scripts\train_reasoning_rl.py --ckpt checkpoints\reasoning_sft\best_model.pt --out checkpoints\reasoning_rl
"""
import argparse
import copy
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout
from src.training.rl.utils import evaluate, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="SFT checkpoint")
ap.add_argument("--out", default="checkpoints/reasoning_rl")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--G", type=int, default=8, help="attempts per question")
ap.add_argument("--batch", type=int, default=4, help="questions per step")
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--beta", type=float, default=0.04, help="weight of the KL term")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(a.seed)
torch.manual_seed(a.seed)

tok = load_tokenizer(a.tokenizer)
model, model_config = load_model(a.ckpt, dev)
ref = copy.deepcopy(model).eval().requires_grad_(False)   # frozen copy: the anchor for the KL term
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
train = load_jsonl(f"{a.data}/train.jsonl")
test = load_jsonl(f"{a.data}/test.jsonl")

acc, fmt = evaluate(model, tok, test)
print(f"before GRPO: accuracy {acc:.3f}  format {fmt:.3f}", flush=True)

for step in range(a.steps):
    stats = []
    for ex in random.sample(train, a.batch):
        p = prompt_ids(tok, ex["prompt"])
        seqs, mask = rollout(model, p, G=a.G, eos_id=tok.eos_token_id)                      # 1. try
        texts = [tok.decode(s[len(p):][m.bool()].tolist()) for s, m in zip(seqs, mask)]
        r = torch.tensor([reward(t, ex["answer"]) for t in texts], device=dev)              # 2. grade
        model.eval()                                     # generate() left eval mode on; dropout is 0 anyway
        lp = completion_logprobs(model, seqs, len(p))                                       # 3. score
        with torch.no_grad():
            lp_ref = completion_logprobs(ref, seqs, len(p))
        loss, kl = grpo_loss(lp, lp_ref, r, mask, beta=a.beta)                              # 4. compare
        (loss / a.batch).backward()
        stats.append((r.mean().item(), kl.item()))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if step % 10 == 0:
        mean_r = sum(s[0] for s in stats) / len(stats)
        mean_kl = sum(s[1] for s in stats) / len(stats)
        print(f"step {step:4d}  reward {mean_r:.3f}  kl {mean_kl:.4f}", flush=True)

acc, fmt = evaluate(model, tok, test)
print(f"after GRPO:  accuracy {acc:.3f}  format {fmt:.3f}", flush=True)
Path(a.out).mkdir(parents=True, exist_ok=True)
torch.save({"model_state_dict": model.state_dict(), "config": {"model_config": model_config}},
           f"{a.out}/best_model.pt")
print("saved", f"{a.out}/best_model.pt")
