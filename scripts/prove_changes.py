#!/usr/bin/env python3
r"""REASONING v5: nine ways to change one question. Does the model's answer follow?

The answer MUST MOVE (saying the usual number for the word fails these, because that number stays the same):
  one_out       one copy of the word taken out          goes down by 1
  one_in        one more copy put in                    goes up by 1
  swapped       one copy replaced by another word       goes down by 1
  two           two copies in (or two copies out)       goes up (or down) by 2
  other_word    same story, a different word is asked   becomes the count of that word
The answer MUST STAY (these alone prove nothing: a model that always says the same number passes them):
  different_out a different word taken out
  different_in  a different word put in
  shuffled      the lines in another order
  moved         one copy moved to another place

Two scores per test:  moved right = the answer moved by exactly the right amount
                      both right  = and both answers are the true count
Then, per question: how many of the five MUST MOVE tests are passed (questions with 1 or 2 copies, where all five fit).

usage:
  .venv\Scripts\python.exe scripts\prove_changes.py --models "Old SFT|checkpoints\...|short" "New SFT|checkpoints\...|short" --out runs\reasoning_v5\changes_1.json
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import asked_word
from make_reasoning_data import count_word
from prove_reasoning import build, put_in, share, story_lines, take_out
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import load_jsonl, load_model, write_batched

MUST_MOVE = ["one_out", "one_in", "swapped", "two", "other_word"]
MUST_STAY = ["different_out", "different_in", "shuffled", "moved"]


def swap(lines, word, new, rng):
    """One copy of the word replaced by another word."""
    places = [(i, m.span()) for i, s in enumerate(lines) for m in re.finditer(rf"\b{word}\b", s, re.IGNORECASE)]
    i, (start, end) = rng.choice(places)
    return lines[:i] + [lines[i][:start] + new + lines[i][end:]] + lines[i + 1:]


def nine_changes(ex, pool, top, kind, rng):
    """One question -> {test: changed question}. A test that does not fit is left out. pool = all asked words."""
    lines, word, n = story_lines(ex["prompt"]), asked_word(ex["prompt"]), ex["answer"]
    out = lambda s: take_out(s, rf"\b{word}\b", rng)
    add = lambda s: put_in(s, word, rng)
    in_story = sorted({w for w in re.findall(r"\b[a-z]{2,}\b", " ".join(lines).lower()) if w != word})
    different = rng.choice(in_story)
    absent = rng.choice([w for w in pool if w != word and count_word(w, " ".join(lines)) == 0])
    counts = {w: count_word(w, " ".join(lines)) for w in in_story if w in pool}
    askable = [w for w, c in counts.items() if c != n and c <= top] or ([absent] if n > 0 else [])

    new = {"different_out": take_out(lines, rf"\b{different}\b", rng), "different_in": put_in(lines, absent, rng),
           "shuffled": rng.sample(lines, len(lines))}
    if n >= 1:
        new["one_out"], new["swapped"], new["moved"] = out(lines), swap(lines, word, absent, rng), add(out(lines))
    if n < top:
        new["one_in"] = add(lines)
    if n >= 2:
        new["two"] = out(out(lines))
    elif n + 2 <= top:
        new["two"] = add(add(lines))
    changed = {test: build(s, word, kind) for test, s in new.items()}
    if askable:
        changed["other_word"] = build(lines, rng.choice(askable), kind)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name|checkpoint|kind of steps (short or marked)")
    ap.add_argument("--data", default="output/reasoning_fair/test.jsonl")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"{a.out} exists. Old results are kept: choose a new --out.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
    everything = load_jsonl(a.data)
    pool = sorted({asked_word(ex["prompt"]) for ex in everything})
    top = max(ex["answer"] for ex in everything)
    data = everything[: a.n]
    results = []
    for spec in a.models:
        name, path, kind = spec.split("|")
        model, _ = load_model(path, dev)
        rng = random.Random(0)                                              # the same changes for every model
        rows = []                                                           # (question number, test, question)
        for i, ex in enumerate(data):
            rows.append((i, "original", build(story_lines(ex["prompt"]), asked_word(ex["prompt"]), kind)))
            rows += [(i, test, q) for test, q in nine_changes(ex, pool, top, kind, rng).items()]
        said = {(i, t): parse_answer(text) for (i, t, _), text in zip(rows, write_batched(model, tok, [q for _, _, q in rows]))}
        truth = {(i, t): q["answer"] for i, t, q in rows}

        moved, both = {}, {}
        for (i, t) in truth:
            if t != "original":
                before, after = said[i, "original"], said[i, t]
                moved[i, t] = None not in (before, after) and after - before == truth[i, t] - truth[i, "original"]
                both[i, t] = before == truth[i, "original"] and after == truth[i, t]
        res = {"name": name, "checkpoint": path, "data": a.data, "n": len(data), "tests": {},
               "right": share([said[i, "original"] == truth[i, "original"] for i in range(len(data))])}
        print(f"\n===== {name} =====   {path}\noriginal questions right: {res['right']:.3f} of {len(data)}")
        for title, tests in [("THE ANSWER MUST MOVE", MUST_MOVE), ("THE ANSWER MUST STAY", MUST_STAY)]:
            print(title)
            for t in tests:
                keys = [k for k in moved if k[1] == t]
                res["tests"][t] = {"n": len(keys), "moved_right": share([moved[k] for k in keys]), "both_right": share([both[k] for k in keys])}
                r = res["tests"][t]
                print(f"  {t:14s} moved right {r['moved_right']:.3f}   both right {r['both_right']:.3f}   of {r['n']}")
        full = [i for i in range(len(data)) if all((i, t) in moved for t in MUST_MOVE)]
        passed = Counter(sum(both[i, t] for t in MUST_MOVE) for i in full)
        res["passed_of_five"] = {k: passed[k] for k in range(6)}
        print(f"HOW MANY OF THE FIVE MUST-MOVE TESTS PASSED (both answers right), {len(full)} questions")
        for k in range(6):
            print(f"  {k} of 5: {passed[k]:5d} questions  {passed[k] / max(len(full), 1):.1%}", flush=True)
        results.append(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"\nsaved {a.out}\nDONE")


if __name__ == "__main__":
    main()
