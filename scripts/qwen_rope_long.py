"""QWEN ROPE LONG TEST: does the wrong RoPE base (10000 instead of 1,000,000) hurt on LONGER text?

The short prompts in qwen_check.py were only ~10-30 tokens. There, base 10000 still answered right.
Here: a ~600-token story with one fact near the start, and a question about it at the end.
Each run: my code with base 1e6 (correct) vs base 10000, on 5 different facts. Greedy answers.
Compares every position's top-1 prediction with the correct model too.

Run:  .venv\\Scripts\\python.exe scripts\\qwen_rope_long.py      (CPU, ~3-5 min)
Writes: runs\\qwen_rope_long_<time>\\report.txt + RUN_LABEL.txt
"""
import gc
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.qwen import QwenTokenizer, load_my_qwen  # noqa: E402

TOK = QwenTokenizer()
FILLER = ("The day was quiet. Birds sang in the trees and the wind moved the grass. "
          "People walked to the market and talked about the weather. ") * 18
FACTS = [("Tom's dog is called", "Biscuit"), ("The secret door code is", "4817"),
         ("Anna's favourite fruit is the", "mango"), ("The red boat belongs to", "Captain Ruiz"),
         ("The old clock tower was built in", "1873")]
OUT = ROOT / "runs" / f"qwen_rope_long_{datetime.now():%Y%m%d_%H%M%S}"
OUT.mkdir(parents=True)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def prompt(fact, answer):
    q = f"{fact} {answer}. {FILLER}\nQuestion: {fact} what? Reply with just the answer."
    return TOK.chat_prompt(q, think=False)


@torch.no_grad()
def greedy(model, ids, n=8):
    logits, _, past = model(torch.tensor([ids]), past_kvs=None, use_cache=True)
    first = logits[0].argmax(-1)
    out = []
    for _ in range(n):
        nxt = int(logits[0, -1].argmax())
        if nxt in TOK.stop_ids:
            break
        out.append(nxt)
        logits, _, past = model(torch.tensor([[nxt]]), past_kvs=past, use_cache=True)
    return TOK.decode(out).strip(), first


results = {}
for name, brk in (("correct (base 1,000,000)", None), ("wrong (base 10000)", "rope_10000")):
    say(f"== {name}")
    model = load_my_qwen(break_it=brk)
    results[name] = []
    for fact, ans in FACTS:
        ids = TOK.encode(prompt(fact, ans))
        said, top1 = greedy(model, ids)
        results[name].append((said, top1))
        say(f"   {len(ids)} tokens | truth {ans!r:16} | said {said!r}")
    del model
    gc.collect()

good, bad = results["correct (base 1,000,000)"], results["wrong (base 10000)"]
right_good = sum(a.lower() in s.lower() for (s, _), (_, a) in zip(good, FACTS))
right_bad = sum(a.lower() in s.lower() for (s, _), (_, a) in zip(bad, FACTS))
agree = sum(float((g[1] == b[1]).float().mean()) for g, b in zip(good, bad)) / len(FACTS)
say(f"\n== Right answers: correct base {right_good}/5, wrong base {right_bad}/5")
say(f"   next-word predictions that agree with the correct model, over all positions: {agree:.0%}")
(OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
(OUT / "RUN_LABEL.txt").write_text(
    "What: my code running Qwen3-1.7B on ~600-token stories, RoPE base 1e6 (correct) vs 10000 (wrong).\n"
    "Why: the short-prompt break-it test showed base 10000 still answers short prompts right; check longer text.\n"
    f"Result: right answers {right_good}/5 vs {right_bad}/5; per-position agreement with the correct model {agree:.0%}.\n"
    "Verdict: see report.txt.\n", encoding="utf-8")
print(f"Saved in {OUT}")
