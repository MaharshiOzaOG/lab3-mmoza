#!/usr/bin/env python3
r"""REASONING step 1: make checkable questions from TinyStories.

Task: a short passage (3 to 5 numbered lines from one story) and the question
"How many times does the word X appear?". The program counts, so the answer is always right.
The <think> trace is also written by the program, one line at a time, with a running total:

    <think> line 1 has 0, total 0. line 2 has 1, total 1. line 3 has 0, total 1. </think> Answer: 1

SFT teaches this format. GRPO then only needs the answer checker (src/training/rl/rewards.py).

usage:
  .venv\Scripts\python.exe scripts\make_reasoning_data.py
  (writes output\reasoning\train.jsonl and test.jsonl)
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

# Words used for "0 times" questions: common TinyStories words that are NOT in the passage.
ZERO_WORDS = ["dog", "cat", "ball", "tree", "park", "happy", "sun", "toy", "bird", "red",
              "big", "car", "cake", "fish", "boat", "flower", "moon", "box", "hat", "duck"]


def split_sentences(text):
    """One story -> list of sentences. Short and simple sentences only."""
    text = text.replace("\n", " ")
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if 3 <= len(p.split()) <= 15]


def count_word(word, sentence):
    """How many times the whole word appears (case does not matter)."""
    return len(re.findall(rf"\b{word}\b", sentence.lower()))


def make_example(sentences, rng):
    """sentences -> one {prompt, completion, answer} example."""
    words = Counter(re.findall(r"[a-z]+", " ".join(sentences).lower()))
    # Pick the answer first (0, 1, 2 or 3) so every answer is equally common.
    # Otherwise "always say 1" would already score well.
    want = rng.choice([0, 1, 2, 3])
    if want == 0:
        pool = [w for w in ZERO_WORDS if words[w] == 0]
    else:
        pool = [w for w, c in words.items() if c == want and len(w) >= 2]
    if not pool:
        return None  # this passage has no word with that count: skip it
    word = rng.choice(pool)

    per_line = [count_word(word, s) for s in sentences]
    passage = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    prompt = f"{passage}\nQuestion: How many times does the word \"{word}\" appear?\n"

    steps = []
    total = 0
    for i, c in enumerate(per_line):
        total += c
        steps.append(f"line {i + 1} has {c}, total {total}.")
    completion = "<think> " + " ".join(steps) + f" </think> Answer: {total}"
    return {"prompt": prompt, "completion": completion, "answer": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", default="output/english_data/tinystories_train_3k.jsonl")
    ap.add_argument("--out", default="output/reasoning")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    stories = [json.loads(line)["text"] for line in open(a.stories, encoding="utf-8")]
    stories = [split_sentences(s) for s in stories]
    stories = [s for s in stories if len(s) >= 5]
    cut = int(len(stories) * 0.9)  # test passages come from stories never used in training

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, pool, n in [("train", stories[:cut], a.n_train), ("test", stories[cut:], a.n_test)]:
        answers = Counter()
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            written = 0
            while written < n:
                story = rng.choice(pool)
                k = rng.randint(3, 5)                     # passage length: 3 to 5 lines
                start = rng.randrange(len(story) - k + 1)
                ex = make_example(story[start:start + k], rng)
                if ex is None:
                    continue
                f.write(json.dumps(ex) + "\n")
                answers[ex["answer"]] += 1
                written += 1
        print(split, n, "examples, answer counts:", dict(sorted(answers.items())))
    print("wrote", out)


if __name__ == "__main__":
    main()
