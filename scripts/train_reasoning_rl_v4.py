#!/usr/bin/env python3
r"""REASONING v4: GRPO on FAIR questions, learning from the first mistake of every attempt.

Why v4: checks after v3 showed that the first SFT model did not count. It said the usual number for the
asked word, which the old questions allowed (see scripts\make_fair_questions.py). GRPO can only make a skill
stronger that the model already has a little of. So the order is now:
  1. fair questions, where guessing scores 25%
  2. SFT on them, until the model really counts                      (checkpoint given with --ckpt)
  3. GRPO from that checkpoint, with a better reward                 (this script)
v1, v2 and v3 are kept as they were.

One step of GRPO:
  try      the model answers every question a few times (it samples, so the attempts differ)
  grade    is everything right? (a right number after wrong steps does not count) and where is the first mistake? (src\training\rl\process_rewards_v4.py)
  compare  attempts at the same question: better than their average = more likely, worse = less likely
  stay     a small penalty (KL) for moving too far away from the SFT model

usage (from the project folder):
  .venv\Scripts\python.exe scripts\train_reasoning_rl_v4.py --ckpt checkpoints\reasoning_sft_marked\best_model.pt --out checkpoints\reasoning_rl_v4
  to continue after a stop:  the same command with --resume added
"""
import argparse
import copy
import csv
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.process_rewards_v4 import step_advantages
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout_many
from src.training.rl.utils import group_by_length, load_jsonl, load_model, prompt_ids, score_texts, write_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="SFT checkpoint (also the frozen reference for the KL term)")
ap.add_argument("--out", required=True, help="NEW folder for this run (old runs are never overwritten)")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", nargs="+", default=["output/reasoning_marked"], help="folders with train.jsonl and dev.jsonl")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=64, help="questions per step")
ap.add_argument("--G", type=int, default=4, help="attempts per question")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--warmup", type=int, default=25, help="steps to raise the lr from 0 to --lr")
ap.add_argument("--beta", type=float, default=0.02, help="weight of the KL term")
ap.add_argument("--w_answer", type=float, default=0.5, help="weight of the final-answer advantage")
ap.add_argument("--w_step", type=float, default=1.0, help="weight of the first-mistake advantage")
ap.add_argument("--length_norm", type=float, default=64, help="every answer's loss is divided by this")
ap.add_argument("--max_new_tokens", type=int, default=0, help="0 = the longest correct answer + 10")
ap.add_argument("--chunk", type=int, default=32, help="answers per forward pass (memory only, same result)")
ap.add_argument("--amp", action="store_true", help="half precision (bfloat16): faster")
ap.add_argument("--dev_n", type=int, default=600, help="dev questions per folder and check")
ap.add_argument("--eval_every", type=int, default=200, help="steps between dev checks (a multiple of 10)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from <out>\\checkpoint_latest.pt")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = Path(a.out)

if a.resume:
    ck = torch.load(out / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    steps_wanted = a.steps
    for k, v in ck["args"].items():               # continue with the run's OWN settings
        setattr(a, k, v)
    a.steps, a.resume = steps_wanted, True        # only the number of steps may change
else:
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty. Old runs are kept: choose a new --out (or add --resume).")
    out.mkdir(parents=True, exist_ok=True)
assert a.eval_every % 10 == 0, "--eval_every must be a multiple of 10"

tok = load_tokenizer(a.tokenizer)
model, model_config = load_model(a.ckpt, dev)
model.eval()                                              # dropout is 0 anyway; gradients still flow
ref = copy.deepcopy(model).requires_grad_(False)          # frozen SFT copy: the anchor for the KL term
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
half = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp)

train = [ex for folder in a.data for ex in load_jsonl(f"{folder}/train.jsonl")]
devsets = {Path(folder).name: load_jsonl(f"{folder}/dev.jsonl")[: a.dev_n] for folder in a.data}
buckets = {n: qs for n, qs in group_by_length(tok, train).items() if len(qs) >= a.batch}   # {question length: questions}
lengths = list(buckets)
sizes = [len(buckets[n]) for n in lengths]
if not a.max_new_tokens:
    a.max_new_tokens = 10 + max(len(tok.encode(ex["completion"], add_special_tokens=False)) for d in devsets.values() for ex in d)
print(f"{sum(sizes)} GRPO questions, answers up to {a.max_new_tokens} tokens", flush=True)


def check_dev():
    """Greedy answers to the dev questions of every folder -> (mean share with every step right, text to print, numbers)"""
    parts, numbers = [], []
    for name, data in devsets.items():
        with half():
            texts = write_batched(model, tok, data, max_new_tokens=a.max_new_tokens)
        right, steps_right = score_texts(texts, data)
        parts.append(f"{name}: answers right {right:.3f}, every step right {steps_right:.3f}")
        numbers += [f"{right:.4f}", f"{steps_right:.4f}"]
    return sum(float(x) for x in numbers[1::2]) / len(devsets), "   ".join(parts), numbers   # best = most answers with EVERY step right


def show_example():
    """One dev question and what the model writes now, to follow along in the window."""
    ex = list(devsets.values())[-1][1]
    print(ex["prompt"] + "MODEL WRITES:\n" + write_batched(model, tok, [ex], max_new_tokens=a.max_new_tokens)[0], flush=True)


def save(path, step, best_dev, full=False):
    """Write to a .tmp file first, then swap it in: a stop in the middle can never break the old file."""
    ck = {"model_state_dict": model.state_dict(), "config": {"model_config": model_config},
          "step": step, "best_dev": best_dev, "args": vars(a)}
    if full:                                              # everything needed to continue exactly
        ck["optimizer_state_dict"] = opt.state_dict()
        ck["warmup_state_dict"] = warmup.state_dict()
        ck["rng"] = (random.getstate(), torch.get_rng_state(),
                     torch.cuda.get_rng_state_all() if dev.type == "cuda" else None)
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, path)


DEV_COLUMNS = [f"{name}_{what}" for name in devsets for what in ("right", "steps")]
COLUMNS = ["step", "right", "steps_right", "kl", "grad_norm", "learning", "s_per_step"] + DEV_COLUMNS
if a.resume:
    model.load_state_dict(ck["model_state_dict"])
    opt.load_state_dict(ck["optimizer_state_dict"])
    warmup.load_state_dict(ck["warmup_state_dict"])
    py_state, cpu_state, cuda_state = ck["rng"]
    random.setstate(py_state)
    torch.set_rng_state(cpu_state.cpu())
    if cuda_state is not None and dev.type == "cuda":
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_state])
    start, best_dev = ck["step"], ck["best_dev"]
    with open(out / "rl_log.csv") as f:                   # drop log rows written after this checkpoint
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= start]
    with open(out / "rl_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"resumed at step {start}, best dev score so far {best_dev:.3f}", flush=True)
else:
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    start = 0
    best_dev, text, numbers = check_dev()
    print(f"SFT START  DEV  {text}", flush=True)
    if min(float(x) for x in numbers[1::2]) < 0.05:
        sys.exit("One data folder has almost no right steps yet. GRPO can only strengthen what is there: do SFT on it first.")
    show_example()
    save(out / "best_model.pt", 0, best_dev)              # if GRPO never beats SFT on dev, best = SFT
    save(out / "checkpoint_latest.pt", 0, best_dev, full=True)
    with open(out / "rl_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerow([0, "", "", "", "", "", ""] + numbers)

stats = {k: [] for k in ["right", "steps_right", "kl", "grad_norm", "learning", "sec"]}
eval_seconds = 120.0
for step in range(start, a.steps):
    t0 = time.time()
    n = random.choices(lengths, weights=sizes)[0]          # one question length per step, so no padding is needed
    qs = random.sample(buckets[n], a.batch)
    with half():                                           # 1. try
        rolls = rollout_many(model, [prompt_ids(tok, ex["prompt"]) for ex in qs], G=a.G,
                             max_new_tokens=a.max_new_tokens, eos_id=tok.eos_token_id)

    all_A = []
    for ex, (seqs, mask) in zip(qs, rolls):                # 2. grade, 3. compare
        attempts = [row[n:n + int(m)] for row, m in zip(seqs.tolist(), mask.sum(1).tolist())]     # up to and incl. EOS
        correct = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
        r = torch.tensor([reward(tok.decode([t for t in ids if t != tok.eos_token_id]), ex["answer"]) for ids in attempts])
        A_step, mistakes = step_advantages(attempts, correct, mask.size(1))  # (G, N): the first mistake
        earned = torch.tensor([float(m is None) for m in mistakes])          # a right number after wrong steps is luck: no reward
        A_answer = (earned - earned.mean()).unsqueeze(1)                     # (G, 1): the final number, really earned
        A = a.w_answer * A_answer + a.w_step * A_step                       # (G, N)
        all_A.append(A)
        stats["right"].append((r >= 1.0).float().mean().item())
        stats["steps_right"].append(sum(m is None for m in mistakes) / a.G)
        stats["learning"].append(float(A.abs().sum() > 0))                  # did this question teach anything?

    A = torch.cat(all_A).to(dev)                           # (questions * G, N)
    seqs = torch.cat([s for s, _ in rolls])
    mask = torch.cat([m for _, m in rolls])
    for b in range(0, len(seqs), a.chunk):                 # 4. update, a few answers at a time
        s, m = seqs[b:b + a.chunk], mask[b:b + a.chunk]
        with half():
            lp = completion_logprobs(model, s, n)
            with torch.no_grad():
                lp_ref = completion_logprobs(ref, s, n)
        loss, kl = grpo_token_loss(lp, lp_ref, A[b:b + a.chunk], m, beta=a.beta, length=a.length_norm)
        (loss * len(s) / len(seqs)).backward()
        stats["kl"].append(kl.item())
    stats["grad_norm"].append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    warmup.step()
    opt.zero_grad(set_to_none=True)
    stats["sec"].append(time.time() - t0)
    done = step + 1

    if done == start + 1 and dev.type == "cuda":
        print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    if done % 10 == 0 or done == a.steps:
        mean = {k: sum(v) / max(len(v), 1) for k, v in stats.items()}
        numbers = [""] * len(DEV_COLUMNS)
        if done % a.eval_every == 0 or done == a.steps:
            t1 = time.time()
            score, text, numbers = check_dev()
            eval_seconds = time.time() - t1
            if score > best_dev:
                best_dev = score
                save(out / "best_model.pt", done, best_dev)
            save(out / "checkpoint_latest.pt", done, best_dev, full=True)
            print(f"step {done:5d}  DEV  {text}   (best score {best_dev:.3f})", flush=True)
            show_example()
        evals_left = (a.steps - done) // a.eval_every
        left = (mean["sec"] * (a.steps - done) + evals_left * eval_seconds) / 60
        print(f"step {done:5d}  attempts: answer right {mean['right']:.3f}, every step right {mean['steps_right']:.3f}  "
              f"questions that taught something {mean['learning']:.2f}  kl {mean['kl']:.4f}  grad {mean['grad_norm']:.2f}  "
              f"{mean['sec']:.1f} s/step  ~{left:.0f} min left", flush=True)
        with open(out / "rl_log.csv", "a", newline="") as f:
            csv.writer(f).writerow([done, f"{mean['right']:.4f}", f"{mean['steps_right']:.4f}", f"{mean['kl']:.5f}",
                                    f"{mean['grad_norm']:.3f}", f"{mean['learning']:.3f}", f"{mean['sec']:.2f}"] + numbers)
        stats = {k: [] for k in stats}

save(out / "final_model.pt", a.steps, best_dev)
print(f"DONE  best dev score {best_dev:.3f}. The test questions are only used by scripts\\prove_reasoning.py", flush=True)
