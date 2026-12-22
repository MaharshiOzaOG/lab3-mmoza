#!/usr/bin/env python3
r"""REASONING v5: the same fair questions, but with steps that really help the model to count.

Old steps:  line 1 has 0, total 0. line 2 has 1, total 1.
    To write one number the model must find line 2, find the word in it and count, all inside its head.
New steps:  write the story again, and put a number behind the asked word every time it shows up.

    Question: How many times does the word "his" appear?
    <think>
    1. Timmy had a tutor named Miss Lucy.
    2. Miss Lucy always helped Timmy with his (1) homework.
    3. Timmy felt lucky to have Miss Lucy as his (2) tutor.
    </think> Answer: 2

    Now every step is small: "is the word I just wrote the asked word? Then write the next number."
    And everyone can see on the screen which words the model counted.

Reads  output\reasoning_fair\*.jsonl (scripts\make_fair_questions.py), writes output\reasoning_marked\*.jsonl:
the same questions, answers and order. Only the steps are different.

usage:
  .venv\Scripts\python.exe scripts\make_marked_steps.py
"""
import argparse
import json
import re
import sys
from pathlib import Path


def asked_word(prompt):
    return re.search(r'Question: .* the word "([a-z]+)"', prompt).group(1)


def marked_completion(prompt):
    """Question text -> the steps and the answer, written by the program (so they are always right)."""
    story = prompt.split("\nQuestion:")[0]
    count = 0

    def add_number(match):
        nonlocal count
        count += 1
        return f"{match.group(0)} ({count})"

    marked = re.sub(rf"\b{asked_word(prompt)}\b", add_number, story, flags=re.IGNORECASE)
    return f"<think>\n{marked}\n</think> Answer: {count}", count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="output/reasoning_fair")
    ap.add_argument("--out", default="output/reasoning_marked")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        n = 0
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for line in open(f"{a.data}/{split}.jsonl", encoding="utf-8"):
                ex = json.loads(line)
                ex["completion"], count = marked_completion(ex["prompt"])
                assert count == ex["answer"], ex["prompt"]          # both ways of counting must agree
                f.write(json.dumps(ex) + "\n")
                n += 1
        print(split, n, "questions")
    print("wrote", out)


if __name__ == "__main__":
    main()
