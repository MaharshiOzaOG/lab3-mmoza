r"""REASONING: does a model count, or does it guess the number from the word itself?

"the" usually appears 2 or 3 times in a passage, "park" once. So a model could check whether the word
is there at all and then say the usual number for that word, without counting anything.

Test 1  word guess: what does such a guess score, and how often does the model say the same number?
Test 2  usual / unusual: is the model right when the true count is NOT the usual one for that word?
Test 3  take one away: change ONE copy of the word in the passage into "some". The true count drops by 1.
        A model that counts must lower its answer. As a control, a different word is changed instead.

run from the project folder:
  .venv\Scripts\python.exe runs\reasoning_checks\check_word_guess.py --ckpt checkpoints\reasoning_quick_sft\best_model.pt
"""
import argparse
import random
import re
import sys
from collections import Counter, defaultdict

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import load_jsonl, load_model, predict_batched

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--data", default="output/reasoning/dev1000.jsonl")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
data = load_jsonl(a.data)
train = load_jsonl("output/reasoning/train.jsonl")


def word_of(ex):
    return re.search(r'Question: .* the word "([a-z]+)"', ex["prompt"]).group(1)


def change_one(ex, target, rng):
    """The same question with one copy of `target` in the passage replaced by "some"."""
    passage, question = ex["prompt"].split("\nQuestion:")
    places = [m.span() for m in re.finditer(rf"\b{target}\b", passage, re.IGNORECASE)]
    start, end = rng.choice(places)
    return {**ex, "prompt": passage[:start] + "some" + passage[end:] + "\nQuestion:" + question}


def share(xs):
    return sum(xs) / max(len(xs), 1)


# The usual count of each word, learned from the SFT questions (only questions where the word appears).
seen, overall = defaultdict(Counter), Counter()
for ex in train:
    if ex["answer"] > 0:
        seen[word_of(ex)][ex["answer"]] += 1
        overall[ex["answer"]] += 1


def usual(ex):
    return (seen[word_of(ex)] or overall).most_common(1)[0][0]


appears = [ex for ex in data if ex["answer"] > 0]
rng = random.Random(0)
take, less, other = [], [], []
for ex in appears:
    if ex["answer"] < 2 or word_of(ex) == "some":
        continue
    passage = ex["prompt"].split("\nQuestion:")[0]
    different = [w for w in re.findall(r"[a-z]{2,}", passage.lower()) if w not in (word_of(ex), "some")]
    take.append(ex)
    less.append(change_one(ex, word_of(ex), rng))
    other.append(change_one(ex, rng.choice(different), rng))

print(f"{len(data)} questions, the word appears in {len(appears)}")
print(f"guess = 0 if the word is not there, else its usual number: right {share([(usual(ex) if ex['answer'] else 0) == ex['answer'] for ex in data]):.3f}")

for path in a.ckpt:
    model, _ = load_model(path, dev)
    ans = predict_batched(model, tok, data)
    pairs = [(p, ex) for p, ex in zip(ans, data) if ex["answer"] > 0]
    easy = [p == ex["answer"] for p, ex in pairs if usual(ex) == ex["answer"]]
    hard = [p == ex["answer"] for p, ex in pairs if usual(ex) != ex["answer"]]
    print(f"\n{path}")
    print(f"  right, all questions                        {share([p == ex['answer'] for p, ex in zip(ans, data)]):.3f}")
    print(f"  right, word not there                       {share([p == 0 for p, ex in zip(ans, data) if ex['answer'] == 0]):.3f}")
    for n in (1, 2, 3):
        print(f"  right, true count {n}                         {share([p == n for p, ex in pairs if ex['answer'] == n]):.3f}")
    print(f"  says the word's usual number                {share([p == usual(ex) for p, ex in pairs]):.3f}   (of {len(pairs)} where it appears)")
    print(f"  right when the count is the usual one       {share(easy):.3f}   of {len(easy)}")
    print(f"  right when the count is NOT the usual one   {share(hard):.3f}   of {len(hard)}")
    before, after, control = (predict_batched(model, tok, x) for x in (take, less, other))
    print(f"  one copy of the word taken away: answer goes down {share([y is not None and x is not None and y < x for x, y in zip(before, after)]):.3f}   of {len(take)}")
    print(f"  a different word changed instead: goes down       {share([y is not None and x is not None and y < x for x, y in zip(before, control)]):.3f}")
    print(f"  right before {share([x == ex['answer'] for x, ex in zip(before, take)]):.3f}, "
          f"right after one is taken away {share([y == ex['answer'] - 1 for y, ex in zip(after, take)]):.3f}", flush=True)
print("\nDONE")
