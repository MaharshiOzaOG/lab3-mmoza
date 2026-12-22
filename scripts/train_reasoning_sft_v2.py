#!/usr/bin/env python3
r"""REASONING v5, step 1: SFT on steps that help the model to count (scripts\make_marked_steps.py).

Starts from the old SFT checkpoint and teaches it to write the story again and number the asked word.
Every few hundred steps it answers dev questions it has never seen, and prints:
  answers right      the final number is right           (guessing gives 0.25)
  every step right   the whole text is right: every word copied, every number in the right place

usage (from the project folder):
  .venv\Scripts\python.exe scripts\train_reasoning_sft_v2.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt --out checkpoints\reasoning_sft_marked
"""
import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import load_jsonl, load_model, prompt_ids, score_texts, write_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="checkpoint to start from")
ap.add_argument("--out", required=True, help="NEW folder (old runs are never overwritten)")
ap.add_argument("--data", nargs="+", default=["output/reasoning_marked"], help="one or more folders")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--dev_n", type=int, default=600, help="dev questions per folder and check")
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue after a stop: the same command with --resume added")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = Path(a.out)
if out.exists() and any(out.iterdir()) and not a.resume:
    sys.exit(f"{out} is not empty. Old runs are kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)
random.seed(a.seed)
torch.manual_seed(a.seed)

tok = load_tokenizer(a.tokenizer)
model, model_config = load_model(a.ckpt, dev)


def encode(ex):
    """question + correct steps -> (token ids, number of question tokens)"""
    p = prompt_ids(tok, ex["prompt"])
    c = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
    return torch.tensor(p + c, dtype=torch.int32), len(p)


train = [encode(ex) for folder in a.data for ex in load_jsonl(f"{folder}/train.jsonl")]
devsets = [load_jsonl(f"{folder}/dev.jsonl")[: a.dev_n] for folder in a.data]
devset = [ex for d in devsets for ex in d]
print(f"{len(train)} training questions, {len(devset)} dev questions", flush=True)

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")


def lr_at(step):
    """Up for the first `warmup` steps, then slowly down to 0 (cosine)."""
    if step < a.warmup:
        return a.lr * step / a.warmup
    return a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))


def save(name, step, right):
    torch.save({"model_state_dict": model.state_dict(), "config": {"model_config": model_config},
                "step": step, "dev_right": right, "args": vars(a)}, out / name)


best, total, order, first = -1.0, 0.0, [], 1
if a.resume:
    ck = torch.load(out / "latest.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    best, first = ck["best"], ck["step"] + 1
    random.seed(a.seed + first)                                  # a new random order for the rest
    print(f"continuing at step {first}, best so far {best:.3f}", flush=True)
log = open(out / "sft_log.csv", "a" if a.resume else "w", newline="")
writer = csv.writer(log)
if not a.resume:
    writer.writerow(["step", "loss", "dev_right", "dev_steps_right"])
t0 = time.time()
for step in range(first, a.steps + 1):
    if len(order) < a.batch:
        order = random.sample(range(len(train)), len(train))     # a new random order for every pass
    chunk = [train[order.pop()] for _ in range(a.batch)]
    longest = max(len(ids) for ids, _ in chunk)
    ids = torch.zeros(a.batch, longest, dtype=torch.long)         # 0 = padding
    target = torch.zeros(a.batch, longest, dtype=torch.long)      # 0 = no loss (question tokens and padding)
    for g, (row, n_prompt) in enumerate(chunk):
        ids[g, : len(row)] = row
        target[g, n_prompt: len(row)] = row[n_prompt:]
    ids, target = ids.to(dev), target.to(dev)

    for group in opt.param_groups:
        group["lr"] = lr_at(step)
    model.train()
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        logits = model(ids[:, :-1])[0]                            # predict token t+1 from tokens up to t
        loss = F.cross_entropy(logits.flatten(0, 1).float(), target[:, 1:].flatten(), ignore_index=0)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    total += loss.item()

    if step % 100 == 0 and step % a.eval_every:
        left = (time.time() - t0) / (step - first + 1) * (a.steps - step) / 60
        print(f"step {step:5d}  loss {total / (step % a.eval_every):.4f}  ~{left:.0f} min left", flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        texts = write_batched(model, tok, devset)
        right, steps_right = score_texts(texts, devset)
        mean_loss = total / ((step - 1) % a.eval_every + 1)
        total = 0.0
        start = 0
        for folder, d in zip(a.data, devsets):                    # the score of every folder on its own
            r, s = score_texts(texts[start:start + len(d)], d)
            print(f"            {Path(folder).name}: answers right {r:.3f}  every step right {s:.3f}", flush=True)
            start += len(d)
        print(f"step {step:5d}  loss {mean_loss:.4f}  DEV: answers right {right:.3f}  every step right {steps_right:.3f}"
              f"  ({time.time() - t0:.0f} s so far)", flush=True)
        writer.writerow([step, f"{mean_loss:.5f}", f"{right:.4f}", f"{steps_right:.4f}"])
        log.flush()
        if steps_right > best:
            best = steps_right
            save("best_model.pt", step, right)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "best": best, "step": step}, out / "latest.tmp")
        (out / "latest.tmp").replace(out / "latest.pt")             # swapped in at once, so a stop cannot break it
print("one dev question:\n" + devset[1]["prompt"] + "MODEL WRITES:\n" + texts[1], flush=True)
save("final_model.pt", a.steps, right)
print(f"DONE  best dev, every step right: {best:.3f}")
