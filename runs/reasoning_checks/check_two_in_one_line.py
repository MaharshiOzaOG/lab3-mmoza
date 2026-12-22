r"""Can the model count two copies in ONE line, or does it only see "the word is in this line, yes or no"?
usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_two_in_one_line.py checkpoints\reasoning_sft_fair\step_6000.pt
"""
import re
import sys

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import load_jsonl, load_model, write_batched

counts = lambda text: [int(c) for c in re.findall(r"has (\d+)", text)]
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
model, _ = load_model(sys.argv[1], torch.device("cuda" if torch.cuda.is_available() else "cpu"))
data = [ex for ex in load_jsonl("output/reasoning_fair/test.jsonl") if max(counts(ex["completion"])) >= 2]
texts = write_batched(model, tok, data, max_new_tokens=90)
right = [parse_answer(t) == ex["answer"] for t, ex in zip(texts, data)]
rule = [sum(c > 0 for c in counts(ex["completion"])) for ex in data]
print(f"{len(data)} test questions with 2 or more copies in one line")
print(f"answers right:                              {sum(right) / len(data):.3f}")
print(f"answers the 'yes or no per line' number:    {sum(parse_answer(t) == r for t, r in zip(texts, rule)) / len(data):.3f}")
said = [(s, c) for t, ex in zip(texts, data) for s, c in zip(counts(t), counts(ex["completion"])) if c >= 2]
print(f"lines with 2+ copies counted right:         {sum(s == c for s, c in said) / len(said):.3f} of {len(said)}   (written as 1: {sum(s == 1 for s, _ in said) / len(said):.3f})")
print("DONE")
