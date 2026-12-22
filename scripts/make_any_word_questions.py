#!/usr/bin/env python3
r"""REASONING v7: the same short stories, but asking about THOUSANDS of different words.

Why: the models learned to count only the 100 to 200 words they were trained on. For a new word such as "hat"
they often write 0 on every line. To count ANY word, the training has to ask about very many words.

How one question is made:
  a story of 3 to 5 lines, a random word, and an answer picked first: 0, 1, 2 or 3, equally often.
  Words in the story are replaced by the asked word until it is there exactly that many times.
  As many OTHER random words are swapped in too, so an odd-looking word says nothing about the answer.
Words kept out of training, for the final test: the 200 words of output\reasoning_fair_new_words
and the words of the handmade stories.

usage (CPU, about a minute):
  .venv\Scripts\python.exe scripts\make_any_word_questions.py --out output\reasoning_v7_any_word
"""
import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import asked_word
from make_reasoning_data import count_word, split_sentences
from prove_reasoning import build

ap = argparse.ArgumentParser()
ap.add_argument("--stories", default="output/english_data/tinystories_train_full.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--n_train", type=int, default=100_000)
a = ap.parse_args()
rng = random.Random(7)
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)


def passages(first, last):
    with open(a.stories, encoding="utf-8") as f:
        for line in itertools.islice(f, first, last):
            story, k = split_sentences(json.loads(line)["text"]), rng.choice([3, 4, 5])
            if len(story) >= k:
                start = rng.randrange(len(story) - k + 1)
                yield story[start:start + k]


held_out = {asked_word(json.loads(x)["prompt"]) for x in open("output/reasoning_fair_new_words/test.jsonl", encoding="utf-8")}
held_out |= {row.split("|")[0].strip() for row in open("runs/reasoning_v6/handmade_stories.txt", encoding="utf-8") if row.strip() and row[0] != "#"}
often = Counter(w for s in passages(300_000, 350_000) for w in re.findall(r"\b[a-z]{2,}\b", " ".join(s).lower()))
WORDS = sorted(w for w, c in often.items() if c >= 5 and w not in held_out)
print(f"{len(WORDS)} words to ask about, {len(held_out)} words kept out for the final test", flush=True)


def make(sentences):
    """One story -> one question. None if the story does not fit."""
    word, n = rng.choice(WORDS), rng.randint(0, 3)
    lines = [s.split(" ") for s in sentences]
    plain = [(i, k) for i, ws in enumerate(lines) for k, w in enumerate(ws) if re.fullmatch(r"[A-Za-z]+[.,!?]?", w)]
    if count_word(word, " ".join(sentences)) or len(plain) < 12:
        return None
    if n >= 2 and rng.random() < 0.5:                              # half of the time two copies in one line
        i = rng.choice([p[0] for p in plain])
        same = [p for p in plain if p[0] == i]
        first = rng.sample(same, 2) if len(same) >= 2 else []
    else:
        first = []
    rest = [p for p in plain if p not in first]
    rng.shuffle(rest)
    places = (first + rest)[:3 + rng.randint(0, 2)]                # n for the asked word, the others for other words
    for j, (i, k) in enumerate(places):
        new = word if j < n else rng.choice([w for w in rng.sample(WORDS, 5) if w != word])
        old = lines[i][k]
        end = old[-1] if old[-1] in ".,!?" else ""
        lines[i][k] = (new.capitalize() if old[0].isupper() else new) + end
    q = build([" ".join(ws) for ws in lines], word, "short")
    return q if q["answer"] == n else None


for name, first, last, size in [("train", 350_000, 1_700_000, a.n_train), ("dev", 1_700_000, 1_800_000, 2000), ("test", 1_800_000, 2_100_000, 4000)]:
    questions = []
    for s in passages(first, last):
        q = make(s)
        if q:
            questions.append(q)
        if len(questions) == size:
            break
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    print(name, len(questions), "questions, answers:", dict(sorted(Counter(q["answer"] for q in questions).items())),
          f"{len({asked_word(q['prompt']) for q in questions})} different words", flush=True)
print(questions[0]["prompt"] + questions[0]["completion"])
