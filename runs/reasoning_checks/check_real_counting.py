r"""REASONING: does a model really count line by line, or does it only get the final number right?

Greedy answers to the dev questions, for each checkpoint:
  final right          the final number is right (all questions)
  answers 0            how often it answers 0 (next to how often 0 is the truth)
Only questions where the word appears (true answer 1, 2 or 3):
  line counts right    share of lines with the right count, next to "write 0 on every line"
  right steps          among RIGHT final answers: how many have every line count right too
  right line           word appears once and the answer is right: is the 1 on the line that has the word?
                       (next to guessing a line)
  line counts, helped  the same line counts when the model reads the CORRECT steps before each line
Bug check: text written with and without the KV cache must be the same.

run from the project folder:
  .venv\Scripts\python.exe runs\reasoning_checks\check_real_counting.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v3 import STEP, gold_counts
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import group_by_length, load_jsonl, load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--data", default="output/reasoning/dev1000.jsonl")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
data = load_jsonl(a.data)


def share(xs):
    return sum(xs) / max(len(xs), 1)


@torch.no_grad()
def answers(model, use_cache=True, questions=data):
    """[(example, the text the model wrote)], greedy."""
    out = []
    for group in group_by_length(tok, questions).values():
        ids = torch.tensor([prompt_ids(tok, ex["prompt"]) for ex in group], device=dev)
        rows = model.generate(ids, 96, do_sample=False, use_cache=use_cache)[:, ids.size(1):].tolist()
        for ex, row in zip(group, rows):
            if tok.eos_token_id in row:
                row = row[: row.index(tok.eos_token_id)]
            out.append((ex, tok.decode(row)))
    return out


@torch.no_grad()
def helped_line_counts(model, ex):
    """Give the model the correct trace; at every "has", is its next token the right count?"""
    p = prompt_ids(tok, ex["prompt"])
    c = tok.encode(ex["completion"], add_special_tokens=False)
    best = model(torch.tensor([p + c], device=dev))[0][0].argmax(-1).tolist()   # best next token everywhere
    # The token right after " has" decides the count: " " (then "0") for 0, " 1" for 1, " 2" for 2 ...
    places = [k + 1 for k, piece in enumerate(token_pieces(tok, c)) if piece == " has"]
    return [best[len(p) + k - 1] == c[k] for k in places]


zeros_true = share([ex["answer"] == 0 for ex in data])
for path in a.ckpt:
    model, _ = load_model(path, dev)
    model.eval()
    res = answers(model)
    final = [parse_answer(t) == ex["answer"] for ex, t in res]
    zero = [parse_answer(t) == 0 for _, t in res]

    lines_ok, lines_zero, steps_ok, line_ok, line_guess, helped = [], [], [], [], [], []
    for (ex, text), right in zip(res, final):
        truth = gold_counts(ex["completion"])
        if ex["answer"] == 0:
            continue
        wrote = {int(line): int(count) for line, count, _ in STEP.findall(text)}
        got = [wrote.get(i + 1) for i in range(len(truth))]
        lines_ok += [g == t for g, t in zip(got, truth)]
        lines_zero += [t == 0 for t in truth]
        helped += helped_line_counts(model, ex)
        if right:
            steps_ok.append(got == truth)
            if ex["answer"] == 1:
                line_ok.append(got == truth)
                line_guess.append(1 / len(truth))

    print(f"\n{path}")
    print(f"  final right          {share(final):.3f}   ({len(data)} questions)")
    print(f"  answers 0            {share(zero):.3f}   (true share {zeros_true:.3f})")
    print(f"  line counts right    {share(lines_ok):.3f}   (write 0 on every line: {share(lines_zero):.3f})")
    print(f"  right steps          {share(steps_ok):.3f}   of {len(steps_ok)} right answers")
    print(f"  right line           {share(line_ok):.3f}   of {len(line_ok)} (guessing a line: {share(line_guess):.3f})")
    print(f"  line counts, helped  {share(helped):.3f}")
    same = [x[1] == y[1] for x, y in zip(answers(model, True, data[:40]), answers(model, False, data[:40]))]
    print(f"  same text with and without KV cache: {sum(same)} of {len(same)}", flush=True)
print("\nDONE")
