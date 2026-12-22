#!/usr/bin/env python3
r"""REASONING v2: fresh questions for GRPO, plus a dev set to pick the best checkpoint.

Both come from the TRAINING stories only, with new random passages and words (other seeds),
and skip any question that is already in train.jsonl (the SFT data).
  rl_train.jsonl  30,000 questions GRPO practises on (new to the model, so its answers still vary)
  dev.jsonl          300 questions to check progress and keep the best checkpoint
The test set (held-out stories) is used only at the very end.

usage:
  .venv\Scripts\python.exe scripts\make_reasoning_rl_data.py
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "scripts")
from make_reasoning_data import make_example, split_sentences  # same question maker as the SFT data


def make_questions(stories, n, rng, skip):
    """n new questions from these stories; none of them in `skip` (a set of prompts)."""
    out = []
    while len(out) < n:
        story = rng.choice(stories)
        k = rng.randint(3, 5)
        start = rng.randrange(len(story) - k + 1)
        ex = make_example(story[start:start + k], rng)
        if ex is None or ex["prompt"] in skip:
            continue
        skip.add(ex["prompt"])
        out.append(ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", default="output/english_data/tinystories_train_3k.jsonl")
    ap.add_argument("--out", default="output/reasoning")
    ap.add_argument("--n_rl", type=int, default=30000)
    ap.add_argument("--n_dev", type=int, default=300)
    ap.add_argument("--big_dev", type=int, default=0,
                    help="ONLY make dev<N>.jsonl: N dev questions (seed 3), none in train, dev or rl_train")
    a = ap.parse_args()

    # Same stories and the same 90% cut as make_reasoning_data.py: only training stories are used.
    stories = [json.loads(line)["text"] for line in open(a.stories, encoding="utf-8")]
    stories = [split_sentences(s) for s in stories]
    stories = [s for s in stories if len(s) >= 5]
    train_stories = stories[: int(len(stories) * 0.9)]

    skip = {json.loads(line)["prompt"] for line in open(f"{a.out}/train.jsonl", encoding="utf-8")}
    jobs = [("dev", a.n_dev, 1), ("rl_train", a.n_rl, 2)]
    if a.big_dev:  # a bigger dev set, so a change of a few % is not just noise
        for name in ["dev", "rl_train"]:
            skip |= {json.loads(line)["prompt"] for line in open(f"{a.out}/{name}.jsonl", encoding="utf-8")}
        jobs = [(f"dev{a.big_dev}", a.big_dev, 3)]
    for name, n, seed in jobs:
        data = make_questions(train_stories, n, random.Random(seed), skip)
        with open(Path(a.out) / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex) + "\n")
        print(name, n, "questions, answer counts:", dict(sorted(Counter(ex["answer"] for ex in data).items())))


if __name__ == "__main__":
    main()
