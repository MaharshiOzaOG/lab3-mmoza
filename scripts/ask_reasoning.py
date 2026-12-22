#!/usr/bin/env python3
r"""REASONING v5: try it yourself. Type a story and a word, and watch the model count.

The words the model counted are shown in green with their number. At the end the program counts too,
so you can see right away if the model was right.

usage (from the project folder):
  .venv\Scripts\python.exe scripts\ask_reasoning.py
"""
import argparse
import re
import sys

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import marked_completion
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import load_model, prompt_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/reasoning_sft_marked/best_model.pt")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, _ = load_model(a.ckpt, dev)
model.eval()
print(f"Model: {a.ckpt}\nIt learned on stories of 3 to 5 sentences where the word shows up 0 to 3 times.")

while True:
    story = input("\nStory (3 to 5 sentences, empty = stop): ").strip()
    if not story:
        break
    word = input("Which word should it count? ").strip().lower()
    if not re.fullmatch(r"[a-z]+", word):
        print("One word, letters only.")
        continue
    lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+", story) if s.strip()]
    passage = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(lines))
    prompt = f"{passage}\nQuestion: How many times does the word \"{word}\" appear?\n"
    p = prompt_ids(tok, prompt)
    row = model.generate(torch.tensor([p], device=dev), 250, do_sample=False)[0, len(p):].tolist()
    if tok.eos_token_id in row:
        row = row[: row.index(tok.eos_token_id)]
    text = tok.decode(row)
    print("\n" + prompt + re.sub(r"(\S+ \(\d+\))", "\033[92m\\1\033[0m", text))     # green = counted by the model
    truth = marked_completion(prompt)[1]
    print(f"The program counts {truth}: the model is {'RIGHT' if parse_answer(text) == truth else 'WRONG'}")
