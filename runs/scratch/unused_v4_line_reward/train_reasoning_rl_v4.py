#!/usr/bin/env python3
r"""REASONING v4: GRPO on FAIR questions, with a reward for every line. Starts from the SFT checkpoint.

Why v4: checks after v3 showed that the SFT model does not count. It mostly says the usual number for the
asked word, and the old questions allowed that (see scripts\make_fair_questions.py). So v4 changes:
  1. Fair questions: the word alone says nothing any more. Only reading the story helps.
  2. A better line reward (src\training\rl\process_rewards_v4.py): it sits on the token where the count is
     picked, and "always write 0" gains nothing.
  3. More different questions per step (64 questions x 4 attempts, v3 had 16 x 8): less noisy steps.
  4. The log shows the skill itself: how often one line is counted right.
v1, v2 and v3 are kept as they were.

One step:  try (4 attempts per question)  ->  grade every line and the answer  ->  compare the attempts
with each other  ->  make the better ones more likely, the worse ones less likely.

usage (from the project folder):
  .venv\Scripts\python.exe scripts\train_reasoning_rl_v4.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt --out checkpoints\reasoning_quick_rl_v4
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
from src.training.rl.process_rewards_v3 import gold_counts
from src.training.rl.process_rewards_v4 import grade_lines, line_advantages, zeros_per_one
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout_many
from src.training.rl.skill import finds_the_line, line_skill
from src.training.rl.utils import evaluate_batched, group_by_length, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="SFT checkpoint (also the frozen reference for the KL term)")
ap.add_argument("--out", required=True, help="NEW folder for this run (old runs are never overwritten)")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning_fair")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--batch", type=int, default=64, help="questions per step")
ap.add_argument("--G", type=int, default=4, help="attempts per question")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=25, help="steps to raise the lr from 0 to --lr")
ap.add_argument("--beta", type=float, default=0.02, help="weight of the KL term")
ap.add_argument("--w_answer", type=float, default=0.5, help="weight of the final-answer advantage")
ap.add_argument("--w_line", type=float, default=1.0, help="weight of the per-line advantages")
ap.add_argument("--word_weight", type=float, default=0, help="weight of lines with the word (0 = 0-lines per 1-line in the data)")
ap.add_argument("--dev_n", type=int, default=1200, help="how many dev questions to use")
ap.add_argument("--length_norm", type=float, default=64, help="every answer's loss is divided by this")
ap.add_argument("--chunk", type=int, default=32, help="answers per forward pass (memory only, same result)")
ap.add_argument("--skill_every", type=int, default=50, help="steps between line-skill checks (quick)")
ap.add_argument("--eval_every", type=int, default=300, help="steps between full dev checks (a multiple of 10)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip_test", action="store_true", help="short tests: never look at the test set")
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
assert a.eval_every % 10 == 0 and a.skill_every % 10 == 0, "check steps must be multiples of 10"

tok = load_tokenizer(a.tokenizer)
PIECE = [tok.decode([i]) for i in range(tok.vocab_size)]  # the text of every token, looked up once
model, model_config = load_model(a.ckpt, dev)
model.eval()                                              # dropout is 0 anyway; gradients still flow
ref = copy.deepcopy(model).requires_grad_(False)          # frozen SFT copy: the anchor for the KL term
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))

train = load_jsonl(f"{a.data}/train.jsonl")
devset = load_jsonl(f"{a.data}/dev.jsonl")[: a.dev_n]
buckets = {n: qs for n, qs in group_by_length(tok, train).items() if len(qs) >= a.batch}   # {prompt length: questions}
lengths = list(buckets)
sizes = [len(buckets[n]) for n in lengths]
WEIGHT = a.word_weight or zeros_per_one([gold_counts(ex["completion"]) for ex in train])
print(f"{sum(sizes)} GRPO questions, {len(devset)} dev questions, a line with the word weighs {WEIGHT:.2f}", flush=True)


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


def show_example():
    """One dev question and what the model writes now (greedy), to follow along in the window."""
    ex = devset[0]
    p = prompt_ids(tok, ex["prompt"])
    row = model.generate(torch.tensor([p], device=dev), 96, do_sample=False)[0, len(p):].tolist()
    print(f"    {ex['prompt'].strip()}\n    model: {tok.decode(row).strip()}\n    truth: {ex['completion']}", flush=True)


COLUMNS = ["step", "right", "word_lines", "other_lines", "kl", "grad_norm", "skill_word", "skill_other", "finds_line", "dev_acc", "s_per_step"]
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
    best_dev, _ = evaluate_batched(model, tok, devset)
    skill = line_skill(model, tok, devset)
    print(f"SFT start: dev accuracy {best_dev:.3f}   one line right: with the word {skill[0]:.3f}, without {skill[1]:.3f}   "
          f"finds the line {finds_the_line(model, tok, devset):.3f}", flush=True)
    show_example()
    save(out / "best_model.pt", 0, best_dev)              # if GRPO never beats SFT on dev, best = SFT
    save(out / "checkpoint_latest.pt", 0, best_dev, full=True)
    with open(out / "rl_log.csv", "w", newline="") as f:
        csv.DictWriter(f, COLUMNS).writeheader()

stats = {k: [] for k in ["right", "word_lines", "other_lines", "kl", "grad_norm", "sec"]}
eval_seconds = 120.0
for step in range(start, a.steps):
    t0 = time.time()
    n = random.choices(lengths, weights=sizes)[0]          # a prompt length (common lengths more often)
    qs = random.sample(buckets[n], a.batch)
    rolls = rollout_many(model, [prompt_ids(tok, ex["prompt"]) for ex in qs], G=a.G, eos_id=tok.eos_token_id)   # 1. try

    all_A = []
    for ex, (seqs, mask) in zip(qs, rolls):                # 2. grade and compare the attempts at each question
        truth = gold_counts(ex["completion"])
        pieces = [[PIECE[t] for t in s[n:n + int(m.sum())]] for s, m in zip(seqs.tolist(), mask)]
        texts = ["".join(p) for p in pieces]
        r = torch.tensor([reward(t, ex["answer"]) for t in texts])
        graded = [grade_lines(t, truth, p) for t, p in zip(texts, pieces)]
        A_answer = (r - r.mean()).unsqueeze(1)                                        # (G, 1): the final answer
        A_line = line_advantages(graded, truth, mask.size(1), WEIGHT)                 # (G, N): each line
        all_A.append(a.w_answer * A_answer + a.w_line * A_line)
        stats["right"].append((r >= 1.0).float().mean().item())
        for line, _, right in (x for g in graded for x in g):
            if line <= len(truth):
                stats["word_lines" if truth[line - 1] > 0 else "other_lines"].append(float(right))

    A = torch.cat(all_A).to(dev)                           # (questions * G, N)
    seqs = torch.cat([s for s, _ in rolls])
    mask = torch.cat([m for _, m in rolls])
    for b in range(0, len(seqs), a.chunk):                 # 3. score and update, a few answers at a time
        s, m = seqs[b:b + a.chunk], mask[b:b + a.chunk]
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
        row = [done] + [f"{mean[k]:.4f}" for k in ["right", "word_lines", "other_lines", "kl", "grad_norm"]]
        text = (f"step {done:5d}  answers right {mean['right']:.3f}  lines right: with the word {mean['word_lines']:.3f}, "
                f"without {mean['other_lines']:.3f}  kl {mean['kl']:.4f}  grad {mean['grad_norm']:.2f}  {mean['sec']:.1f} s/step")
        if done % a.skill_every == 0 or done == a.steps:
            skill = line_skill(model, tok, devset)
            finds = finds_the_line(model, tok, devset)
            row += [f"{skill[0]:.4f}", f"{skill[1]:.4f}", f"{finds:.4f}"]
            text += f"  | DEV one line right: with {skill[0]:.3f}, without {skill[1]:.3f}, finds the line {finds:.3f}"
        else:
            row += ["", "", ""]
        dev_acc = ""
        if done % a.eval_every == 0 or done == a.steps:
            t1 = time.time()
            acc, _ = evaluate_batched(model, tok, devset)
            eval_seconds = time.time() - t1
            if acc > best_dev:
                best_dev = acc
                save(out / "best_model.pt", done, best_dev)
            save(out / "checkpoint_latest.pt", done, best_dev, full=True)
            print(f"step {done:5d}  DEV ACCURACY {acc:.3f}  (best {best_dev:.3f}, SFT start in the log above)", flush=True)
            show_example()
            dev_acc = f"{acc:.4f}"
        evals_left = (a.steps - done) // a.eval_every
        left = (mean["sec"] * (a.steps - done) + evals_left * eval_seconds) / 60
        print(f"{text}  ~{left:.0f} min left", flush=True)
        with open(out / "rl_log.csv", "a", newline="") as f:
            csv.writer(f).writerow(row + [dev_acc, f"{mean['sec']:.2f}"])
        stats = {k: [] for k in stats}

save(out / "final_model.pt", a.steps, best_dev)
if a.skip_test:
    sys.exit(0)
test = load_jsonl(f"{a.data}/test.jsonl")
for name, path in [("SFT start", a.ckpt), ("GRPO, last step", out / "final_model.pt"), ("GRPO, best on dev", out / "best_model.pt")]:
    m, _ = load_model(path, dev)
    acc, _ = evaluate_batched(m, tok, test)
    print(f"TEST ACCURACY  {name}: {acc:.3f}", flush=True)
