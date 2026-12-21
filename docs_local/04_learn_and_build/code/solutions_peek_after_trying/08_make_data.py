#!/usr/bin/env python3
"""scripts/make_reasoning_data.py -- checkable questions from your own Shakespeare text.

Task: "How many times does WORD appear?"  The answer is computed, so it is always right,
and the <think> trace is written by the program, line by line, so SFT can learn the format.
usage: python scripts/make_reasoning_data.py --text output/tinyshakespeare/input.txt --out output/reasoning
"""
import argparse, json, random, re
from collections import Counter
from pathlib import Path

WORDS = ["love", "lord", "king", "good", "heart", "death", "night", "man", "sweet", "thou"]

def count(word, line):
    return len(re.findall(rf"\b{word}\b", line.lower()))

def make_example(lines, rng):
    counts = Counter(re.findall(r"[a-z]+", " ".join(lines).lower()))
    want = rng.choice([0, 1, 2, 3])                     # balance the answers, or "always 1" wins
    pool = [w for w, c in counts.items() if (c >= 3 if want == 3 else c == want)] if want else []
    if want == 0 or not pool:
        pool = [w for w in WORDS if counts[w] == 0] or WORDS
    word = rng.choice(pool)
    per_line = [count(word, l) for l in lines]
    prompt = "Passage:\n" + "\n".join(lines) + f'\nQuestion: How many times does "{word}" appear?\n'
    steps = " ".join(f"line {i + 1}: {c}." for i, c in enumerate(per_line))
    completion = f"<think> {steps} total {sum(per_line)} </think> Answer: {sum(per_line)}"
    return {"prompt": prompt, "completion": completion, "answer": sum(per_line)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="output/reasoning")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    lines = [l.strip() for l in Path(a.text).read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().endswith(":")]          # drop "ROMEO:" speaker tags
    cut = int(len(lines) * 0.9)                                     # test passages never seen in training
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hist = {}
    for split, pool, n in [("train", lines[:cut], a.n), ("test", lines[cut:], 500)]:
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                start = rng.randrange(len(pool) - 6)
                ex = make_example(pool[start:start + rng.randint(3, 6)], rng)
                f.write(json.dumps(ex) + "\n")
                hist[ex["answer"]] = hist.get(ex["answer"], 0) + 1
        print(split, "answer histogram:", dict(sorted(hist.items())))
        hist.clear()
    print("wrote", out)

if __name__ == "__main__":
    main()
