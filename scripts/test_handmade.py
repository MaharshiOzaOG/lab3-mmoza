#!/usr/bin/env python3
r"""REASONING v6: handmade stories that come from none of the data files. Shows every answer.

Stories file: one per line,  word | line / line / line      (add your own, 3 to 5 lines, the word 0 to 3 times)
usage:
  .venv\Scripts\python.exe scripts\test_handmade.py --models "New SFT|checkpoints\...\best_model.pt" --stories runs\reasoning_v6\handmade_stories.txt
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from prove_reasoning import build
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import load_model, write_batched

TRAINED = 'How many times does the word "{}" appear?'                 # the only wording in the training data
NEW_WORDINGS = ['How many times is the word "{}" in the story?', 'How often does the word "{}" appear?',
                'Count the word "{}".', 'How many times do you see the word "{}"?']

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True, help="name|checkpoint")
ap.add_argument("--stories", default="runs/reasoning_v6/handmade_stories.txt")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
questions, asked = [], []
for row in open(a.stories, encoding="utf-8"):
    if row.strip() and not row.startswith("#"):
        word, story = row.split("|")
        questions.append(build([s.strip() for s in story.split("/")], word.strip().lower(), "short"))
        asked.append(word.strip().lower())
answers = {}
for spec in a.models:
    name, path = spec.split("|")
    model, _ = load_model(path, dev)
    answers[name] = write_batched(model, tok, questions, max_new_tokens=90)
for i, q in enumerate(questions):
    print("\n" + q["prompt"] + f"TRUE ANSWER: {q['answer']}")
    for name, texts in answers.items():
        print(f"  {'RIGHT' if parse_answer(texts[i]) == q['answer'] else 'WRONG'}  {name}: {texts[i]}")
print()
for name, texts in answers.items():
    n = sum(parse_answer(t) == q["answer"] for t, q in zip(texts, questions))
    s = sum(t.strip() == q["completion"] for t, q in zip(texts, questions))
    print(f"{name}: {n} of {len(questions)} right, every step right in {s}")

print("\nSAME STORIES, THE QUESTION IN NEW WORDS")
for spec in a.models:
    name, path = spec.split("|")
    model, _ = load_model(path, dev)
    for wording in NEW_WORDINGS:
        new = [{**q, "prompt": q["prompt"].replace(TRAINED.format(w), wording.format(w))} for q, w in zip(questions, asked)]
        assert all(x["prompt"] != q["prompt"] for x, q in zip(new, questions))
        texts = write_batched(model, tok, new, max_new_tokens=90)
        n = sum(parse_answer(t) == q["answer"] for t, q in zip(texts, questions))
        print(f"{name}: {n:2d} of {len(questions)} right   {wording.format('...')}")
print("DONE")
