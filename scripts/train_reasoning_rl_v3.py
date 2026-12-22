#!/usr/bin/env python3
r"""REASONING v3: GRPO with a per-step reward, fixed after the v2 tests. Starts from the SFT checkpoint.

v2 (scripts\train_reasoning_rl_v2.py, kept as it was) LOWERED dev accuracy. An independent review
found why (runs\reasoning_v2\review_findings.txt). What v3 changes:
  1. Reward (src\training\rl\process_rewards_v3.py): steps matched by line number; the count and the
     total graded separately, each only on its own digits; the total must go up by the TRUE count.
  2. Advantage = score - group average, and every answer divided by the same length ("Dr. GRPO").
  3. 16 questions x 8 attempts per step, lr warm-up, KL weight 0.02, and only 1 in 4 answer-0
     questions (the model already gets those right, so they teach nothing).
  4. Logs average 10 steps, plus the gradient size and how many questions gave a learning signal.
  5. Safe resume: settings, optimizer, random state and the log all continue from checkpoint_latest.pt.

usage (from the project folder):
  .venv\Scripts\python.exe scripts\train_reasoning_rl_v3.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt --out checkpoints\reasoning_quick_rl_v3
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
from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v3 import gold_counts, grade_steps, step_advantages
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout_many
from src.training.rl.utils import evaluate_batched, group_by_length, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="SFT checkpoint (also the frozen reference for the KL term)")
ap.add_argument("--out", required=True, help="NEW folder for this run (old runs are never overwritten)")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--dev_file", default="dev1000.jsonl")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=16, help="questions per step")
ap.add_argument("--G", type=int, default=8, help="attempts per question")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--warmup", type=int, default=25, help="steps to raise the lr from 0 to --lr")
ap.add_argument("--beta", type=float, default=0.02, help="weight of the KL term")
ap.add_argument("--w_outcome", type=float, default=0.5, help="weight of the final-answer advantage")
ap.add_argument("--w_step", type=float, default=1.0, help="weight of the per-line count/total advantages")
ap.add_argument("--length_norm", type=float, default=64, help="every answer's loss is divided by this")
ap.add_argument("--zero_keep", type=float, default=0.25, help="share of answer-0 questions kept")
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--eval_every", type=int, default=300, help="steps between dev checks (a multiple of 10)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip_test", action="store_true", help="short tuning runs: never look at the test set")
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
ref = copy.deepcopy(model).eval().requires_grad_(False)   # frozen SFT copy: the anchor for the KL term
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))

pick = random.Random(a.seed)                              # its own generator: the same questions every time
train = [ex for ex in load_jsonl(f"{a.data}/rl_train.jsonl") if ex["answer"] > 0 or pick.random() < a.zero_keep]
devset = load_jsonl(f"{a.data}/{a.dev_file}")
test = load_jsonl(f"{a.data}/test.jsonl")
buckets = group_by_length(tok, train)                     # {prompt length: questions}
lengths = list(buckets)
sizes = [len(buckets[n]) for n in lengths]
print(f"{len(train)} GRPO questions, {len(devset)} dev questions", flush=True)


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


COLUMNS = ["step", "reward", "right", "count_right", "total_right", "kl", "grad_norm", "learning", "dev_acc", "s_per_step"]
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
    print(f"resumed at step {start}, best dev accuracy so far {best_dev:.3f}", flush=True)
else:
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    start = 0
    t0 = time.time()
    best_dev, _ = evaluate_batched(model, tok, devset)
    print(f"SFT start: dev accuracy {best_dev:.3f} ({time.time() - t0:.0f} s)", flush=True)
    if not a.skip_test:
        sft_test, _ = evaluate_batched(model, tok, test)
        print(f"SFT start: test accuracy {sft_test:.3f}", flush=True)
    save(out / "best_model.pt", 0, best_dev)              # if GRPO never beats SFT on dev, best = SFT
    save(out / "checkpoint_latest.pt", 0, best_dev, full=True)
    with open(out / "rl_log.csv", "w", newline="") as f:
        csv.DictWriter(f, COLUMNS).writeheader()

stats = {k: [] for k in ["reward", "right", "count_right", "total_right", "kl", "grad_norm", "learning", "sec"]}
eval_seconds = 120.0
for step in range(start, a.steps):
    t0 = time.time()
    n = random.choices(lengths, weights=sizes)[0]          # a prompt length (common lengths more often)
    group = buckets[n]
    qs = random.sample(group, a.batch) if len(group) >= a.batch else random.choices(group, k=a.batch)
    rolls = rollout_many(model, [prompt_ids(tok, ex["prompt"]) for ex in qs], G=a.G,
                         temperature=a.temperature, eos_id=tok.eos_token_id)          # 1. try (all at once)

    for ex, (seqs, mask) in zip(qs, rolls):
        Nq = int(mask.sum(1).max())                        # this question's longest answer
        seqs, mask = seqs[:, :n + Nq], mask[:, :Nq]        # drop the padding after it (faster)
        pieces = [token_pieces(tok, s[n:][m.bool()].tolist()) for s, m in zip(seqs, mask)]
        texts = ["".join(p) for p in pieces]

        r = torch.tensor([reward(t, ex["answer"]) for t in texts])                    # 2. grade the answer
        A_out = r - r.mean()                                                          #    vs the group average
        steps = [grade_steps(t, gold_counts(ex["completion"])) for t in texts]        #    grade each count/total
        A_step = step_advantages(steps, pieces, Nq)                                   #    (G, Nq) on those digits
        A = (a.w_outcome * A_out.unsqueeze(1) + a.w_step * A_step).to(dev)            #    (G, Nq) per token

        model.eval()                                       # dropout is 0 anyway; gradients still flow
        lp = completion_logprobs(model, seqs, n, a.temperature)                       # 3. score
        with torch.no_grad():
            lp_ref = completion_logprobs(ref, seqs, n, a.temperature)
        loss, kl = grpo_token_loss(lp, lp_ref, A, mask, beta=a.beta, length=a.length_norm)   # 4. compare
        (loss / a.batch).backward()

        real = [st for sts in steps for st in sts if st["real"]]
        stats["reward"].append(r.mean().item())
        stats["right"].append((r >= 1.0).float().mean().item())
        stats["count_right"].append(sum(st["count_ok"] for st in real) / max(len(real), 1))
        stats["total_right"].append(sum(st["total_ok"] for st in real) / max(len(real), 1))
        stats["kl"].append(kl.item())
        stats["learning"].append(float((A.abs() * mask).sum().item() > 0))    # did this question teach anything?
    stats["grad_norm"].append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    warmup.step()
    opt.zero_grad(set_to_none=True)
    stats["sec"].append(time.time() - t0)
    done = step + 1

    if done % 10 == 0 or done == a.steps:
        dev_acc = ""
        if done % a.eval_every == 0 or done == a.steps:
            t1 = time.time()
            acc, _ = evaluate_batched(model, tok, devset)
            eval_seconds = time.time() - t1
            if acc > best_dev:
                best_dev = acc
                save(out / "best_model.pt", done, best_dev)
            save(out / "checkpoint_latest.pt", done, best_dev, full=True)
            print(f"step {done:5d}  DEV ACCURACY {acc:.3f}  (best {best_dev:.3f}, SFT start in log above)", flush=True)
            dev_acc = f"{acc:.3f}"
        mean = {k: sum(v) / max(len(v), 1) for k, v in stats.items()}
        evals_left = (a.steps - done) // a.eval_every
        left = (mean["sec"] * (a.steps - done) + evals_left * eval_seconds) / 60
        print(f"step {done:5d}  reward {mean['reward']:.3f}  right {mean['right']:.3f}  "
              f"counts right {mean['count_right']:.3f}  totals right {mean['total_right']:.3f}  "
              f"kl {mean['kl']:.4f}  grad {mean['grad_norm']:.2f}  learning {mean['learning']:.2f}  "
              f"{mean['sec']:.1f} s/step  ~{left:.0f} min left", flush=True)
        with open(out / "rl_log.csv", "a", newline="") as f:
            csv.writer(f).writerow([done, f"{mean['reward']:.4f}", f"{mean['right']:.4f}", f"{mean['count_right']:.4f}",
                                    f"{mean['total_right']:.4f}", f"{mean['kl']:.5f}", f"{mean['grad_norm']:.3f}",
                                    f"{mean['learning']:.3f}", dev_acc, f"{mean['sec']:.2f}"])
        stats = {k: [] for k in stats}
    if done == start + 1 and dev.type == "cuda":
        print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

save(out / "final_model.pt", a.steps, best_dev)
if a.skip_test:
    sys.exit(0)
final_test, _ = evaluate_batched(model, tok, test)
best, _ = load_model(out / "best_model.pt", dev)
best_test, _ = evaluate_batched(best, tok, test)
print(f"TEST ACCURACY  final model {final_test:.3f}   best-on-dev model {best_test:.3f}   (SFT: 0.660)", flush=True)
