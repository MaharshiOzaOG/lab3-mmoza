#!/usr/bin/env python3
r"""REASONING v8b: the v8 questions after the audit. v8 itself stays as it was.

  1. drops every question whose story has broken characters (not plain ASCII)
  2. adds test_inside_word: the asked word is also hidden inside a longer word ("cat" in "catch"), which must NOT count

usage (CPU, about a minute):  .venv\Scripts\python.exe scripts\clean_v8_questions.py
"""
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import asked_word
from prove_reasoning import build, story_lines
from src.tokenizer.loading import load_tokenizer

old, out = Path("output/reasoning_v8"), Path("output/reasoning_v8b")
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept.")
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(9)
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
kept_out = json.load(open(old / "kept_out_words.json"))
json.dump(kept_out, open(out / "kept_out_words.json", "w"))
tokens = lambda text: re.findall(r"\b[a-z]+\b", text.lower())


def write(name, questions):
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    print(f"{name:18s} {len(questions):7d} questions  answers {dict(sorted(Counter(q['answer'] for q in questions).items()))}", flush=True)


for f in sorted(old.glob("*.jsonl")):
    questions = [json.loads(x) for x in open(f, encoding="utf-8")]
    clean = [q for q in questions if q["prompt"].isascii()]
    print(f"{f.stem}: dropped {len(questions) - len(clean)}")
    write(f.stem, clean)

# ---------- the word inside a longer word ----------
long_words = {w for w in tokens(Path("output/english_data/tinystories_train_3k.jsonl").read_text(encoding="utf-8")) if len(w) >= 5}
pairs = defaultdict(list)                                         # kept-out word -> longer words that contain it
for w in kept_out["test_words"]:
    if len(w) >= 3:
        pairs[w] = sorted(x for x in long_words if w in x and x != w)
pairs = {w: xs for w, xs in pairs.items() if xs}
print(f"{len(pairs)} kept-out words are inside a longer word, such as", [(w, xs[0]) for w, xs in list(pairs.items())[:6]])


def rename(lines, a, b):
    return [re.sub(rf"\b{a}\b", lambda m: b.capitalize() if m.group(0)[0].isupper() else b, s, flags=re.IGNORECASE) for s in lines]


questions, want = [], itertools.cycle([0, 1, 2, 3])
answer = next(want)
with open("output/english_data/tinystories_train_full.jsonl", encoding="utf-8") as f:
    for row in itertools.islice(f, 1_800_000, 2_110_000):
        text = " ".join(json.loads(row)["text"].split())
        story, k = [p for p in re.split(r"(?<=[.!?])\s+", text) if 3 <= len(p.split()) <= 30], rng.randint(3, 10)
        if len(story) < k or not text.isascii():
            continue
        start = rng.randrange(len(story) - k + 1)
        lines = story[start:start + k]
        total = Counter(tokens(" ".join(lines)))
        word = rng.choice(sorted(pairs))
        longer = rng.choice(pairs[word])
        if total[word] or total[longer]:
            continue
        for_long = [w for w, c in total.items() if 1 <= c <= 3 and len(w) >= 2]
        for_word = [w for w, c in total.items() if c == answer and len(w) >= 2]
        if not for_long or (answer and not for_word):
            continue
        x = rng.choice(sorted(for_long))
        lines = rename(lines, x, longer)
        if answer:
            y = rng.choice(sorted(for_word))
            if y == x:
                continue
            lines = rename(lines, y, word)
        q = build(lines, word, "short")
        if q["answer"] == answer and len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False)) <= 398:
            questions.append(q)
            answer = next(want)
            if len(questions) == 1000:
                break
write("test_inside_word", questions)
trick = lambda q: " ".join(story_lines(q["prompt"])).lower().count(asked_word(q["prompt"]))
print(f"counting the hidden ones too would score {sum(trick(q) == q['answer'] for q in questions) / len(questions):.1%} on test_inside_word")
print(questions[1]["prompt"] + questions[1]["completion"])
longest = max(len(tok.encode(json.loads(x)["completion"], add_special_tokens=False)) for f in out.glob("*.jsonl") for x in open(f, encoding="utf-8"))
print("longest answer in tokens:", longest)
print("DONE")
