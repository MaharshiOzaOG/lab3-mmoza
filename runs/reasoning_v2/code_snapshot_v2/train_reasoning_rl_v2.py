#!/usr/bin/env python3
r"""REASONING v2: GRPO with a richer reward, starting from the SFT checkpoint.

What changed from v1 (scripts\train_reasoning_rl.py is kept as it was):
  1. Richer reward (src\training\rl\process_rewards.py): every step is checked (each line's count,
     each running total), not only the final number. A wrong step is pushed down right where it is.
  2. More practice per step: 8 questions x 16 attempts (v1: 4 x 8), on fresh questions (rl_train.jsonl).
     The 8 questions have the same prompt length, so ONE generate() call makes all 128 attempts.
  3. A dev set (dev.jsonl) is checked every --eval_every steps; the best checkpoint is kept.
     The test set is used only at the end.
  4. checkpoint_latest.pt is saved at every check, so a long run can continue with --resume.

usage (from the project folder):
  .venv\Scripts\python.exe scripts\train_reasoning_rl_v2.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt --out checkpoints\reasoning_quick_rl_v2
"""
import argparse
import copy
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.process_rewards import gold_counts, score_steps, step_advantages, token_pieces
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout_many
from src.training.rl.utils import evaluate_batched, group_by_length, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="SFT checkpoint (also the frozen reference for the KL term)")
ap.add_argument("--out", required=True, help="new folder for this run (old runs are never overwritten)")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--batch", type=int, default=8, help="questions per step")
ap.add_argument("--G", type=int, default=16, help="attempts per question")
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--beta", type=float, default=0.04, help="weight of the KL term")
ap.add_argument("--w_outcome", type=float, default=1.0, help="weight of the final-answer advantage")
ap.add_argument("--w_step", type=float, default=1.0, help="weight of the per-step advantage (0 = v1 reward)")
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--dev_file", default="dev.jsonl", help="dev set inside --data (dev1000.jsonl = bigger, less noisy)")
ap.add_argument("--skip_test", action="store_true", help="short tuning runs: never look at the test set")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from <out>\\checkpoint_latest.pt")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

out = Path(a.out)
if (out / "rl_log.csv").exists() and not a.resume:
    sys.exit(f"{out} already has a run. Old runs are kept: choose a new --out, or add --resume.")
out.mkdir(parents=True, exist_ok=True)

tok = load_tokenizer(a.tokenizer)
model, model_config = load_model(a.ckpt, dev)
ref = copy.deepcopy(model).eval().requires_grad_(False)   # frozen SFT copy: the anchor for the KL term
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
train = load_jsonl(f"{a.data}/rl_train.jsonl")
devset = load_jsonl(f"{a.data}/{a.dev_file}")
test = load_jsonl(f"{a.data}/test.jsonl")
buckets = group_by_length(tok, train)                     # {prompt length: questions}
lengths = list(buckets)
sizes = [len(buckets[n]) for n in lengths]


def save(path, step, best_dev, with_optimizer=False):
    ck = {"model_state_dict": model.state_dict(), "config": {"model_config": model_config},
          "step": step, "best_dev": best_dev, "args": vars(a)}
    if with_optimizer:
        ck["optimizer_state_dict"] = opt.state_dict()
    torch.save(ck, path)


if a.resume:
    ck = torch.load(out / "checkpoint_latest.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    opt.load_state_dict(ck["optimizer_state_dict"])
    start, best_dev = ck["step"], ck["best_dev"]
    print(f"resumed at step {start}, best dev accuracy so far {best_dev:.3f}", flush=True)
else:
    start = 0
    t0 = time.time()
    best_dev, _ = evaluate_batched(model, tok, devset)
    print(f"SFT start: dev accuracy {best_dev:.3f} ({len(devset)} questions, {time.time() - t0:.0f} s)", flush=True)
    if not a.skip_test:
        sft_test, _ = evaluate_batched(model, tok, test)
        print(f"SFT start: test accuracy {sft_test:.3f}", flush=True)
    save(out / "best_model.pt", 0, best_dev)              # if GRPO never beats SFT on dev, best = SFT
    with open(out / "rl_log.csv", "w") as f:
        f.write("step,reward,right,step_score,kl,dev_acc,seconds_per_step\n")
random.seed(a.seed + start)
torch.manual_seed(a.seed + start)

t_start = time.time()
for step in range(start, a.steps):
    t0 = time.time()
    n = random.choices(lengths, weights=sizes)[0]          # pick a prompt length (common lengths more often)
    group = buckets[n]
    qs = random.sample(group, a.batch) if len(group) >= a.batch else random.choices(group, k=a.batch)
    rolls = rollout_many(model, [prompt_ids(tok, ex["prompt"]) for ex in qs], G=a.G,
                         temperature=a.temperature, eos_id=tok.eos_token_id)       # 1. try (all at once)

    rewards, rights, step_scores, kls = [], [], [], []
    for ex, (seqs, mask) in zip(qs, rolls):
        pieces = [token_pieces(tok, s[n:][m.bool()].tolist()) for s, m in zip(seqs, mask)]
        texts = ["".join(p) for p in pieces]

        r = torch.tensor([reward(t, ex["answer"]) for t in texts])                   # 2. grade the answer
        A_out = (r - r.mean()) / (r.std() + 1e-4)                                    #    (G,) like v1
        steps = [score_steps(t, gold_counts(ex["completion"])) for t in texts]       #    grade every step
        A_step = step_advantages(steps, pieces, mask.size(1))                        #    (G, N)
        A = (a.w_outcome * A_out.unsqueeze(1) + a.w_step * A_step).to(dev)           #    (G, N) per token

        model.eval()                                          # dropout is 0 anyway; gradients still flow
        lp = completion_logprobs(model, seqs, n)                                     # 3. score
        with torch.no_grad():
            lp_ref = completion_logprobs(ref, seqs, n)
        loss, kl = grpo_token_loss(lp, lp_ref, A, mask, beta=a.beta)                 # 4. compare
        (loss / a.batch).backward()

        rewards.append(r.mean().item())
        rights.append((r >= 1.0).float().mean().item())
        points = sum(s[0] for st in steps for s in st)
        n_steps = sum(len(st) for st in steps)
        step_scores.append(points / max(2 * n_steps, 1))
        kls.append(kl.item())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    sec = time.time() - t0

    done = step + 1
    dev_acc = ""
    if done % a.eval_every == 0 or done == a.steps:
        acc, _ = evaluate_batched(model, tok, devset)
        dev_acc = f"{acc:.3f}"
        if acc > best_dev:
            best_dev = acc
            save(out / "best_model.pt", done, best_dev)
        save(out / "checkpoint_latest.pt", done, best_dev, with_optimizer=True)
        print(f"step {done:5d}  DEV ACCURACY {acc:.3f}  (best {best_dev:.3f})", flush=True)
    if done % 10 == 0 or dev_acc:
        mean = lambda xs: sum(xs) / len(xs)
        left = (time.time() - t_start) / (done - start) * (a.steps - done) / 60
        print(f"step {done:5d}  reward {mean(rewards):.3f}  right {mean(rights):.3f}  "
              f"steps right {mean(step_scores):.3f}  kl {mean(kls):.4f}  {sec:.1f} s/step  ~{left:.0f} min left", flush=True)
        with open(out / "rl_log.csv", "a") as f:
            f.write(f"{done},{mean(rewards):.4f},{mean(rights):.4f},{mean(step_scores):.4f},"
                    f"{mean(kls):.5f},{dev_acc},{sec:.2f}\n")
    if done == start + 1 and dev.type == "cuda":
        print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

save(out / "final_model.pt", a.steps, best_dev)
if a.skip_test:
    sys.exit(0)
final_test, _ = evaluate_batched(model, tok, test)
best, _ = load_model(out / "best_model.pt", dev)
best_test, _ = evaluate_batched(best, tok, test)
print(f"TEST ACCURACY  final model {final_test:.3f}   best-on-dev model {best_test:.3f}", flush=True)
