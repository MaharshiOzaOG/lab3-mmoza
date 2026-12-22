#!/usr/bin/env python3
r"""REASONING v6: fair questions where also TWO copies in ONE line happen often.

Why: in output\reasoning_fair almost every line has 0 or 1 copy. A model that only sees "the word is in this
line, yes or no" and adds the lines up, without counting inside a line, already scores 92% there.
Here, for every answer of 2 or more, HALF of the questions have a line with 2 or more copies.
That "yes or no per line" rule then gets all of those wrong. The rest is as in make_fair_questions.py:
every word is asked equally often with every answer, and train, dev and test use different stories.

usage (CPU):
  .venv\Scripts\python.exe scripts\make_fairer_questions.py --lines 3 4 5 --max_count 3 --out output\reasoning_v6_short
  .venv\Scripts\python.exe scripts\make_fairer_questions.py --lines 6 7 8 --max_count 5 --out output\reasoning_v6_long
"""
import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "scripts")
from make_reasoning_data import count_word, split_sentences
from prove_reasoning import build

ap = argparse.ArgumentParser()
ap.add_argument("--stories", default="output/english_data/tinystories_train_full.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--lines", type=int, nargs="+", required=True, help="lines per story")
ap.add_argument("--max_count", type=int, required=True, help="answers go from 0 to this")
ap.add_argument("--n_words", type=int, default=100, help="how many words to try")
ap.add_argument("--per_box", type=int, default=40, help="training questions per (word, lines, answer), an even number")
a = ap.parse_args()
rng = random.Random(6)
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)


def passages(first, last):
    """Stories first .. last -> from each one a random passage of every length."""
    with open(a.stories, encoding="utf-8") as f:
        for line in itertools.islice(f, first, last):
            story = split_sentences(json.loads(line)["text"])
            for k in a.lines:
                if len(story) >= k:
                    start = rng.randrange(len(story) - k + 1)
                    yield story[start:start + k]


def words_per_line(sentences):
    return [Counter(re.findall(r"[a-z]+", s.lower())) for s in sentences]


def box_sizes(size):
    """{(answer, has a line with 2+ copies): how many questions}"""
    sizes = {(0, False): size, (1, False): size}
    for c in range(2, a.max_count + 1):
        sizes[c, False] = sizes[c, True] = size // 2
    return sizes


def fill_boxes(first, last, words, size, used):
    boxes, sizes, wanted = defaultdict(list), box_sizes(size), set(words)
    for sentences in passages(first, last):
        text, k = " ".join(sentences), len(sentences)
        if text in used:
            continue
        per_line = words_per_line(sentences)
        total = sum(per_line, Counter())
        if rng.random() < 0.25:                                    # a quarter: ask a word that is NOT there
            options = [(w, 0, False) for w in rng.sample(words, 20) if total[w] == 0]
        else:                                                      # else one that is there, the rarest kind first
            options = [(w, c, max(x[w] for x in per_line) >= 2) for w, c in total.items() if w in wanted and c <= a.max_count]
            options.sort(key=lambda o: (-o[1], rng.random()))
        for w, c, double in options:
            if len(boxes[w, k, c, double]) < sizes[c, double]:
                q = build(sentences, w, "short")
                if q["answer"] == c:
                    boxes[w, k, c, double].append(q)
                    used.add(text)
                    break
    return boxes


often = Counter()                                                  # words that often have a line with 2+ copies
for sentences in passages(300_000, 340_000):
    per_line = words_per_line(sentences)
    for w, c in sum(per_line, Counter()).items():
        if c == a.max_count and len(w) >= 2 and max(x[w] for x in per_line) >= 2:
            often[w] += 1
words = [w for w, _ in often.most_common(a.n_words)]
print(f"trying {len(words)} words: {' '.join(words[:40])} ...", flush=True)

used, splits = set(), {}
SIZES = {"train": a.per_box, "dev": 2, "test": 4}
for name, first, last in [("train", 350_000, 1_700_000), ("dev", 1_700_000, 1_800_000), ("test", 1_800_000, 2_100_000)]:
    splits[name] = fill_boxes(first, last, words, SIZES[name], used)
    print(f"{name}: read stories {first} to {last}", flush=True)
pairs = [(w, k) for w in words for k in a.lines
         if all(len(splits[s][w, k, c, d]) == n for s in splits for (c, d), n in box_sizes(SIZES[s]).items())]
print(f"{len(pairs)} (word, lines) pairs are complete, {len({w for w, _ in pairs})} different words")
for name, boxes in splits.items():
    questions = [q for w, k in pairs for (c, d) in box_sizes(SIZES[name]) for q in boxes[w, k, c, d]]
    rng.shuffle(questions)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    rule = sum(len(re.findall(r"has [1-9]", q["completion"])) == q["answer"] for q in questions) / max(len(questions), 1)
    print(name, len(questions), "questions, answers:", dict(sorted(Counter(q["answer"] for q in questions).items())),
          f"  'yes or no per line' rule scores {rule:.3f}")
print("wrote", out)
