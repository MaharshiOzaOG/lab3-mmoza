#!/usr/bin/env python3
r"""REASONING v4: FAIR counting questions. The old questions had a shortcut.

Old questions (scripts\make_reasoning_data.py, kept as it was): "the" was mostly asked when the answer was
2 or 3, "park" when it was 1, and 20 words almost only when it was 0. A guess from the asked word ALONE,
without reading the story, scores 69% on the old test set. The SFT model scores 66%.

Here every word is asked equally often with the answer 0, 1, 2 and 3, and that for passages of 3, 4 and
5 lines. So the word and the passage length say nothing (such a guess gets 25%). Only counting helps.
The prompt and the <think> steps look exactly as before, so the old SFT checkpoint can read them.

Stories: train, dev and test each get their own part of TinyStories, all after the 290k stories
the base model was trained on.
  output\reasoning_fair\train.jsonl, dev.jsonl, test.jsonl

usage (CPU only, about 10 minutes):
  .venv\Scripts\python.exe scripts\make_fair_questions.py
harder questions (longer stories, up to 5 copies), used to test what GRPO adds:
  .venv\Scripts\python.exe scripts\make_fair_questions.py --lines 6 7 8 --max_count 5 --n_words 120 --per_box 20 --out output\reasoning_fair_long
only a test file, with words the model was never asked about in any training:
  .venv\Scripts\python.exe scripts\make_fair_questions.py --only_test --not_these runs\reasoning_v5\words_asked_in_training.json --out output\reasoning_fair_new_words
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
from make_reasoning_data import count_word, split_sentences  # same sentences and same counting as before



def make_question(sentences, word):
    """sentences + word -> {prompt, completion, answer}, the same format as make_reasoning_data.py."""
    passage = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    prompt = f"{passage}\nQuestion: How many times does the word \"{word}\" appear?\n"
    steps = []
    total = 0
    for i, s in enumerate(sentences):
        c = count_word(word, s)
        total += c
        steps.append(f"line {i + 1} has {c}, total {total}.")
    completion = "<think> " + " ".join(steps) + f" </think> Answer: {total}"
    return {"prompt": prompt, "completion": completion, "answer": total}


def passages(path, first, last, rng):
    """Stories first .. last -> from each one a random passage of every length (3, 4 and 5 lines)."""
    with open(path, encoding="utf-8") as f:
        for line in itertools.islice(f, first, last):
            story = split_sentences(json.loads(line)["text"])
            for k in a.lines:
                if len(story) >= k:
                    start = rng.randrange(len(story) - k + 1)
                    yield story[start:start + k]


def words_in(sentences):
    return Counter(re.findall(r"[a-z]+", " ".join(sentences).lower()))


def fill_boxes(source, words, size, rng, used):
    """One box per (word, number of lines, answer). Put `size` questions in every box."""
    boxes = defaultdict(list)
    for sentences in source:
        text = " ".join(sentences)
        if text in used:
            continue
        counts, k = words_in(sentences), len(sentences)
        if rng.random() < 0.25:                    # a quarter of the passages: ask a word that is NOT there
            options = [(w, 0) for w in rng.sample(words, 20) if counts[w] == 0]
        else:                                      # the others: a word that is there; most copies first (hardest to find)
            options = sorted(((w, c) for w, c in counts.items() if w in WORD_SET and c <= a.max_count),
                             key=lambda x: (-x[1], rng.random()))
        for w, c in options:
            if len(boxes[w, k, c]) < size:
                q = make_question(sentences, w)
                if q["answer"] == c:
                    boxes[w, k, c].append(q)
                    used.add(text)                 # one question per passage
                    break
    return boxes


ap = argparse.ArgumentParser()
ap.add_argument("--stories", default="output/english_data/tinystories_train_full.jsonl")
ap.add_argument("--out", default="output/reasoning_fair")
ap.add_argument("--lines", type=int, nargs="+", default=[3, 4, 5], help="lines per story")
ap.add_argument("--max_count", type=int, default=3, help="answers go from 0 to this")
ap.add_argument("--not_these", default="", help="json list of words that must not be asked")
ap.add_argument("--only_test", action="store_true", help="make only test.jsonl")
ap.add_argument("--n_words", type=int, default=200, help="how many words to try")
ap.add_argument("--per_box", type=int, default=40, help="training questions per (word, lines, answer)")
ap.add_argument("--seed", type=int, default=4)
a = ap.parse_args()
rng = random.Random(a.seed)
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)

# 1. Which words appear 3 times (max_count times) in a passage most often? Those can be asked with every answer.
often = Counter()
for sentences in passages(a.stories, 300_000, 350_000, rng):
    often.update(w for w, c in words_in(sentences).items() if c == a.max_count and len(w) >= 2)
skip = set(json.load(open(a.not_these))) if a.not_these else set()
words = [w for w, _ in often.most_common() if w not in skip][: a.n_words]
WORD_SET = set(words)
print(f"trying {len(words)} words: {' '.join(words[:30])} ...", flush=True)

# 2. Fill the boxes, each split from its own stories.
used = set()
splits = {}
parts = [("train", 350_000, 1_700_000, a.per_box), ("dev", 1_700_000, 1_800_000, 1), ("test", 1_800_000, 2_100_000, 2)]
for name, first, last, size in parts[2:] if a.only_test else parts:
    splits[name] = fill_boxes(passages(a.stories, first, last, rng), words, size, rng, used)
    print(f"{name}: read stories {first} to {last}", flush=True)

# 3. Keep a (word, lines) pair only if all its boxes are full in every split. So no word leans to one answer.
sizes = {"train": a.per_box, "dev": 1, "test": 2}
pairs = [(w, k) for w in words for k in a.lines
         if all(len(splits[s][w, k, c]) == sizes[s] for s in splits for c in range(a.max_count + 1))]
print(f"{len(pairs)} (word, lines) pairs are complete, {len({w for w, _ in pairs})} different words")
for name, boxes in splits.items():
    questions = [q for w, k in pairs for c in range(a.max_count + 1) for q in boxes[w, k, c]]
    rng.shuffle(questions)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    print(name, len(questions), "questions, answer counts:", dict(sorted(Counter(q["answer"] for q in questions).items())))
print("wrote", out)
