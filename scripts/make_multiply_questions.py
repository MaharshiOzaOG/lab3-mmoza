#!/usr/bin/env python3
r"""MULTIPLY v1: a x b with every digit step written, all 9 sizes from 1x1 to 3x3 (plan v3).

  1. the test and dev pairs are picked FIRST, then training only gets pairs from the rest
  2. 47 x 86 in a test also blocks 86 x 47 in training
  3. it also blocks hidden copies: 47 x 86 writes out the row 47 x 8, so 47 x 8 may not be a test pair then
  4. numbers never in training: 70 to 79, 900 to 999, and every number with 55 in it
  5. dev and test pairs are never the easy kind that a trick gets right: each needs a carry, and is not 30 x 4
Every size gets its own folder, because the training will go from small to big.

usage (CPU, under a minute):  .venv\Scripts\python.exe scripts\make_multiply_questions.py --out output\multiply_v1
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1)
a_ = ap.parse_args()
out = Path(a_.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
rng = random.Random(a_.seed)
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")

#        size: (training pairs, dev, test on random pairs, test on held-out numbers)
PLAN = {(1, 1): (81, 0, 0, 0), (2, 1): (400, 25, 50, 35), (1, 2): (400, 25, 50, 35), (2, 2): (2000, 100, 250, 100),
        (3, 1): (2000, 100, 250, 100), (1, 3): (2000, 100, 250, 100), (3, 2): (15000, 100, 300, 100),
        (2, 3): (15000, 100, 300, 100), (3, 3): (40000, 100, 500, 100)}
NUMBERS = {1: range(1, 10), 2: range(10, 100), 3: range(100, 1000)}
special = lambda n: 70 <= n <= 79 or 900 <= n <= 999 or "55" in str(n)
key = lambda a, b: (min(a, b), max(a, b))                          # the same for 47 x 86 and 86 x 47
name = lambda size: f"{size[0]}x{size[1]}"


def needs_steps(a, b):
    """False when forgetting the carries, or only using the first digits, already gives the right answer."""
    no_carry = sum(int(x) * int(y) % 10 * 10 ** (i + j) for i, x in enumerate(reversed(str(a))) for j, y in enumerate(reversed(str(b))))
    first = lambda n: int(str(n)[0]) * 10 ** (len(str(n)) - 1)
    return a * b not in (no_carry, first(a) * first(b))


def steps(a, b):
    """The written steps: one row for every digit of b (right to left), then the rows added column by column."""
    text, rows = [], []
    for place, d in enumerate(reversed(str(b))):
        parts, carry, row = [], 0, ""
        for c in reversed(str(a)):
            product = int(c) * int(d)
            total = product + carry
            parts.append(f"{c}x{d}={product}" + (f"+{carry}={total}" if carry else "") + f" w{total % 10} c{total // 10}.")
            row, carry = str(total % 10) + row, total // 10
        row = int(str(carry) + row)
        zeros = "0" * place
        rows.append(int(str(row) + zeros))
        text.append(f"row {d}: " + " ".join(parts) + f" row {row}" + (f" then {zeros} -> {rows[-1]}." if place else "."))
    answer = rows[0]
    if len(rows) > 1:
        width, carry, digits, cols = max(len(str(r)) for r in rows), 0, "", []
        for i in range(width):
            col = [int(str(r).zfill(width)[-1 - i]) for r in rows]
            total = sum(col) + carry
            cols.append(f"col {i + 1}: " + "+".join(map(str, col + ([carry] if carry else []))) + f"={total} w{total % 10} c{total // 10}.")
            digits, carry = str(total % 10) + digits, total // 10
        answer = int(str(carry) + digits)
        text.append("add: " + " + ".join(map(str, rows)) + ". " + " ".join(cols) + f" = {answer}.")
    return "\n".join(text), answer


def question(a, b, **more):
    text, answer = steps(a, b)
    assert answer == a * b
    q = {"prompt": f"Question: {a} x {b} = ?\n", "completion": f"<think> {text} </think> Answer: {answer}", "answer": answer, "a": a, "b": b, **more}
    assert len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False)) + 2 <= 500
    return q


def write(file, questions):
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    print(f"{file.relative_to(out).as_posix():32s} {len(questions):6d}", flush=True)


# ---------- 1. test and dev pairs ----------
used = set()                                                       # every pair of dev and test, in both orders


def pick(size, n, fits):
    free = [(a, b) for a in NUMBERS[size[0]] for b in NUMBERS[size[1]] if fits(a, b) and needs_steps(a, b)] if n else []
    rng.shuffle(free)
    pairs = []
    for a, b in free:
        if len(pairs) < n and key(a, b) not in used:
            used.add(key(a, b))
            pairs.append((a, b))
    assert len(pairs) == n, f"only {len(pairs)} of {n} pairs exist for {name(size)}"
    return pairs


normal = lambda a, b: not special(a) and not special(b)
held = {size: {"dev": pick(size, n_dev, normal), "test": pick(size, n_test, normal), "test_held_out_numbers": pick(size, n_special, lambda a, b: not normal(a, b))}
        for size, (_, n_dev, n_test, n_special) in PLAN.items()}

changes = []
for size in PLAN:
    for a, b in held[size]["test"][:50]:
        changes.append((a, b, b, a, "swap"))                       # the answer stays
        if size[0] == 2:
            changes.append((a, b, 10 * a, b, "zero_at_end"))       # 10 times bigger
        place = rng.randrange(len(str(a)))
        if size[0] + size[1] >= 4 and str(a)[-1 - place] != "9":
            changes.append((a, b, a + 10 ** place, b, "digit_plus_1"))   # the answer moves by b times 1, 10 or 100
dev = {key(*p) for h in held.values() for p in h["dev"]}
changes = [c for c in changes if normal(c[2], c[3]) and key(c[2], c[3]) not in dev]
used |= {key(c[2], c[3]) for c in changes}

# ---------- 2. training pairs from the rest ----------
def allowed(a, b):
    return normal(a, b) and key(a, b) not in used and all(key(a, int(d)) not in used for d in str(b))


for size, (n, *_) in PLAN.items():
    every = len(NUMBERS[size[0]]) * len(NUMBERS[size[1]])
    free = [(a, b) for a in NUMBERS[size[0]] for b in NUMBERS[size[1]] if size == (1, 1) or allowed(a, b)]
    train = rng.sample(free, n)
    print(f"{name(size)}: {every} pairs exist, {len(free)} are free for training, {n} used ({n / every:.0%})")
    write(out / name(size) / "train.jsonl", [question(a, b) for a, b in train])
    for part, pairs in held[size].items():
        if pairs:
            write(out / name(size) / f"{part}.jsonl", [question(a, b) for a, b in pairs])
    if size != (1, 1):
        write(out / name(size) / "train_sample.jsonl", [question(a, b) for a, b in rng.sample(train, min(200, n))])   # to see memorizing
write(out / "test_changes.jsonl", [question(c, d, change=kind, before=[a, b, a * b]) for a, b, c, d, kind in changes])
print("DONE")
