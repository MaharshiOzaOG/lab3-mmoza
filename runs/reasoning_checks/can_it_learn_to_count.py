r"""REASONING: can this small model learn to count line by line at all?

The SFT checkpoint does not really count (check_word_guess.py). Before spending hours on GRPO: keep
training it with plain SFT on the FAIR questions (the correct steps, a constant learning rate) and measure
the counting skill every few hundred steps. If plain SFT cannot teach it, GRPO has little chance.
If it can, this is also the control: what does the same model reach WITHOUT GRPO?

The skill is measured on dev questions, with the correct steps already written before each line:
  finds the line   questions where the word appears once: at line k, is "it is here" more likely when it
                   really is here? 0.5 = no idea, 1.0 = always (the usual AUC score)
  one line right   share of lines counted right, for lines with the word and lines without it
                   ("always 0" gives 0.0 and 1.0)

run from the project folder:
  .venv\Scripts\python.exe runs\reasoning_checks\can_it_learn_to_count.py --out checkpoints\reasoning_sft_fair
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v3 import gold_counts
from src.training.rl.skill import line_skill
from src.training.rl.utils import evaluate_batched, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/reasoning_quick_sft/best_model.pt")
ap.add_argument("--out", required=True, help="NEW folder (old runs are never overwritten)")
ap.add_argument("--data", nargs="+", default=["output/reasoning_fair/train.jsonl"])
ap.add_argument("--dev_file", default="output/reasoning_fair/dev.jsonl")
ap.add_argument("--dev_n", type=int, default=1200, help="how many dev questions to use")
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--check_every", type=int, default=300)
ap.add_argument("--greedy_every", type=int, default=2000, help="full dev accuracy (slow, ~2 min)")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old runs are kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, model_config = load_model(a.ckpt, dev)
random.seed(0)
torch.manual_seed(0)


def encode(ex):
    """-> (all token ids, prompt length, positions of the count tokens, true counts)"""
    p = prompt_ids(tok, ex["prompt"])
    c = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
    # The token right after " has" decides the count: " " (then "0") for 0, " 1" for 1, " 2" for 2 ...
    places = [len(p) + k + 1 for k, piece in enumerate(token_pieces(tok, c)) if piece == " has"]
    return p + c, len(p), places, gold_counts(ex["completion"])


def padded(rows):
    return torch.tensor([r + [0] * (max(map(len, rows)) - len(r)) for r in rows], device=dev)


train = [encode(ex) for path in a.data for ex in load_jsonl(path)]
devset = load_jsonl(a.dev_file)[: a.dev_n]
dev_enc = [encode(ex) for ex in devset if ex["answer"] > 0]
SPACE = tok.encode(" 0", add_special_tokens=False)[0]                  # a count of 0 is two tokens: " " then "0"
print(f"{len(train)} training questions, {len(dev_enc)} dev questions where the word appears", flush=True)


@torch.no_grad()
def finds_the_line():
    """Questions where the word appears once: is "it is here" more likely on the right line? (AUC)"""
    model.eval()
    strata = {}
    once = [enc for enc in dev_enc if sum(enc[3]) == 1]
    for b in range(0, len(once), 32):
        chunk = once[b:b + 32]
        logits = model(padded([row for row, _, _, _ in chunk]))[0]
        for g, (row, _, places, truth) in enumerate(chunk):
            for k in range(truth.index(1) + 1):                      # lines up to the one that has the word
                p_zero = F.softmax(logits[g, places[k] - 1].float(), dim=-1)[SPACE].item()
                strata.setdefault((len(truth), k), []).append((1 - p_zero, truth[k] == 1))
    wins = pairs = 0
    for items in strata.values():                                    # compare only the same line of same-size passages
        here = [s for s, yes in items if yes]
        not_here = [s for s, yes in items if not yes]
        wins += sum((x > y) + 0.5 * (x == y) for x in here for y in not_here)
        pairs += len(here) * len(not_here)
    return wins / max(pairs, 1)


def report(step, loss):
    with_word, without = line_skill(model, tok, devset)
    print(f"step {step:5d}  loss {loss:.4f}  finds the line {finds_the_line():.3f}  "
          f"one line right: with the word {with_word:.3f}, without {without:.3f}  {time.time() - t0:.0f} s", flush=True)


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
t0 = time.time()
report(0, float("nan"))
print(f"step     0  DEV ACCURACY {evaluate_batched(model, tok, devset)[0]:.3f}", flush=True)
total, order = 0.0, []
for step in range(1, a.steps + 1):
    if len(order) < a.batch:
        order = random.sample(range(len(train)), len(train))         # a new random order for every pass
    chunk = [train[order.pop()] for _ in range(a.batch)]
    ids = padded([row for row, _, _, _ in chunk])
    target = ids[:, 1:].clone()
    for g, (_, n_prompt, _, _) in enumerate(chunk):
        target[g, : n_prompt - 1] = 0                                # no loss on the prompt
    for group in opt.param_groups:
        group["lr"] = a.lr * min(1.0, step / 100)                    # short warm-up, then constant
    model.train()
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        logits = model(ids[:, :-1])[0]
        loss = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), ignore_index=0)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    total += loss.item()
    if step % a.check_every == 0:
        report(step, total / a.check_every)
        total = 0.0
        if step == a.check_every and dev.type == "cuda":
            print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    if step % a.greedy_every == 0 or step == a.steps:
        acc, _ = evaluate_batched(model, tok, devset)
        print(f"step {step:5d}  DEV ACCURACY {acc:.3f}", flush=True)
        torch.save({"model_state_dict": model.state_dict(), "config": {"model_config": model_config}, "step": step},
                   out / f"step_{step}.pt")
print("DONE")
