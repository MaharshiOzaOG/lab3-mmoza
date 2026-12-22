#!/usr/bin/env python3
r"""REASONING v8: count ANY word, with no trace in the story of which word is asked or how often.

One story gives FOUR questions with four different answers:
  1. take a story of 3 to 10 lines, with sentences of 3 to 30 words and pick three of its words that repeat 1, 2 and 3 times (sometimes 4 or 5)
  2. rename each of them everywhere to a random new word, for example  dog, dog, dog -> lamp, lamp, lamp
  3. pick a fourth new word that is NOT in the story (answer 0)
  4. ask about all four
So the same story is right with 0, 1, 2 and 3. All the new words look equally odd and repeat too, and which word
gets which count is random. Only finding and counting the asked word helps.

New words: real words and made-up words ("blorin"). In some stories, some copies are in CAPITALS (they count too).
Kept out of training completely, not asked and not in any training story: the dev words and the test words.
Question + steps are never longer than 400 tokens (the model can hold 512). The question is asked in 6 wordings.
The test also has texts from an encyclopedia (WikiText): another style, other words, and 3 wordings never trained.
A part of the training is natural text: the older fair questions (v6_short and reasoning_fair), cleaned the same way.

usage (CPU, a few minutes):  .venv\Scripts\python.exe scripts\make_v8_questions.py --out output\reasoning_v8
"""
import argparse
import glob
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import asked_word
from prove_reasoning import build, story_lines
from src.tokenizer.loading import load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--stories", default="output/english_data/tinystories_train_full.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--n_stories", type=int, default=25_000, help="training stories (4 questions each)")
a = ap.parse_args()
rng = random.Random(8)
out = Path(a.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)
load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
MAX_TOKENS = 400                                                  # question + steps
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
OLD_WORDING = 'How many times does the word "{}" appear?'
TRAIN_WORDINGS = [OLD_WORDING, 'How often does the word "{}" appear?', 'Count the word "{}".', 'How many times is the word "{}" used?',
                  'What is the count of the word "{}"?', 'How many times can you find the word "{}"?']
TEST_WORDINGS = ['Tell me how many times the word "{}" is there.', 'In this text, how many times do you see the word "{}"?',
                 'Please find every copy of the word "{}" and give the number.']
tokens = lambda text: re.findall(r"\b[a-z]+\b", text.lower())


def reword(q, wordings):
    """The same question in another wording."""
    w = asked_word(q["prompt"])
    return {**q, "prompt": q["prompt"].replace(OLD_WORDING.format(w), rng.choice(wordings).format(w))}


def fits_the_model(q):
    return len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False)) + 2 <= MAX_TOKENS


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p for p in parts if 3 <= len(p.split()) <= 30]


def wiki_passages():
    """Encyclopedia paragraphs, 3 to 10 sentences in a row."""
    for part in ("test", "validation", "train"):
        f = glob.glob(str(Path.home() / f".cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/**/wikitext-{part}.arrow"), recursive=True)[0]
        for text in pyarrow.ipc.open_stream(f).read_all()["text"].to_pylist():
            if len(text) < 200 or not text.isascii():
                continue
            for a_, b_ in [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" ,", ","), (" .", "."), (" ;", ";"), (" 's", "'s"), ("( ", "("), (" )", ")")]:
                text = text.replace(a_, b_)
            story, k = split_sentences(text), rng.randint(3, 10)
            if len(story) >= 3:
                start = rng.randrange(max(len(story) - k, 0) + 1)
                yield story[start:start + k]


def passages(first, last):
    with open(a.stories, encoding="utf-8") as f:
        for line in itertools.islice(f, first, last):
            story, k = split_sentences(json.loads(line)["text"]), rng.randint(3, 10)
            if len(story) >= k:
                start = rng.randrange(len(story) - k + 1)
                yield story[start:start + k]


def made_up(n, taken):
    """Words that do not exist: 2 or 3 syllables."""
    words = set()
    while len(words) < n:
        w = "".join(rng.choice("bcdfgklmnprstvz") + rng.choice(["", "", "r", "l"]) + rng.choice("aeiou") for _ in range(rng.choice([2, 2, 3])))
        w += rng.choice(["", "n", "k", "p", "m", "x"])
        if w not in taken:
            words.add(w)
    return sorted(words)


# ---------- the word lists ----------
often = Counter(w for s in passages(300_000, 350_000) for w in tokens(" ".join(s)) if len(w) >= 2)
real = [w for w, c in often.items() if c >= 5]
asked_before = set(json.load(open("runs/reasoning_v5/words_asked_in_training.json"))) | {
    asked_word(ex["prompt"]) for ex in load("output/reasoning_v6_short/train.jsonl")}
natural_test = [ex for ex in load("output/reasoning_fair_new_words/test.jsonl") if asked_word(ex["prompt"]) not in asked_before]
test_words = {asked_word(ex["prompt"]) for ex in natural_test}
fresh = sorted(w for w in real if w not in asked_before | test_words and len(w) >= 3)
rng.shuffle(fresh)
test_words, dev_words = sorted(test_words | set(fresh[:300])), sorted(fresh[300:400])
fake = made_up(4300, set(often))
test_fake, train_fake = fake[::15][:280], None
train_fake = sorted(set(fake) - set(test_fake))
held_out = set(test_words) | set(dev_words) | set(test_fake)
train_words = sorted(set(real) - held_out)
print(f"train: {len(train_words)} real + {len(train_fake)} made-up words | kept out: {len(test_words)} test, {len(dev_words)} dev, {len(test_fake)} made-up test words", flush=True)


def rename(lines, old, new, capitals):
    def one(m):
        if capitals and rng.random() < 0.5:
            return new.upper()
        return new.capitalize() if m.group(0)[0].isupper() else new
    return [re.sub(rf"\b{old}\b", one, s, flags=re.IGNORECASE) for s in lines]


def four_questions(lines, pool, counts, capitals=False):
    """One story -> four questions. None if the story has no words with the wanted counts."""
    per_line = [Counter(tokens(s)) for s in lines]
    total = sum(per_line, Counter())
    olds = []
    for c in counts:
        fits = [w for w, n in total.items() if n == c and w not in olds and len(w) >= 2]
        double = [w for w in fits if max(x[w] for x in per_line) >= 2]
        if c >= 2 and rng.random() < 0.7:                           # mostly two copies in ONE line
            fits = double
        if not fits:
            return None
        olds.append(rng.choice(sorted(fits)))
    news = [w for w in rng.sample(pool, 12) if total[w] == 0][:4]    # the 4th is not in the story: answer 0
    for old, new in zip(olds, news):
        lines = rename(lines, old, new, capitals)
    questions = [build(lines, w, "short") for w in news]
    return questions if [q["answer"] for q in questions] == [*counts, 0] else None


def pick_counts():
    return (1, 2, 3) if rng.random() < 0.5 else tuple(rng.sample([1, 2, 3, 4, 5], 3))


def make(first, last, n, pools, counts=pick_counts, capitals=0.0, avoid=frozenset(), wordings=TRAIN_WORDINGS):
    questions = []
    for lines in passages(first, last):
        if avoid & set(tokens(" ".join(lines))):
            continue
        group = four_questions(lines, rng.choice(pools), counts(), rng.random() < capitals)
        if group and all(map(fits_the_model, group)):
            questions += [reword(q, wordings) for q in group]
            if len(questions) == 4 * n:
                break
    return questions


def other_style(n, known):
    """Encyclopedia texts, nothing renamed: four words the training never used, there 0, 1, 2 and 3 times."""
    texts = list(wiki_passages())
    rng.shuffle(texts)
    unknown = lambda w: w not in known and len(w) >= 3
    pool = sorted({w for t in texts[:3000] for w in tokens(" ".join(t)) if unknown(w)})
    groups, seen = [], set()
    for lines in texts:
        total = Counter(tokens(" ".join(lines)))
        per_line = [Counter(tokens(s)) for s in lines]
        fits = [sorted(w for w, c in total.items() if c == n_ and unknown(w)) for n_ in (1, 2, 3)]
        for j in (1, 2):                                            # two copies in ONE line where the text has that
            fits[j] = [w for w in fits[j] if max(x[w] for x in per_line) >= 2] or fits[j]
        if not all(fits) or " ".join(lines) in seen:
            continue
        seen.add(" ".join(lines))
        words = [rng.choice(f) for f in fits] + [next(w for w in rng.sample(pool, 20) if total[w] == 0)]
        group = [build(lines, w, "short") for w in words]
        if [q["answer"] for q in group] == [1, 2, 3, 0] and all(map(fits_the_model, group)):
            doubles = sum(max(x[q_word] for x in per_line) >= 2 for q_word in words[1:3])
            groups.append((doubles, group))
    groups.sort(key=lambda g: -g[0])                                # texts with two copies in one line first
    print(f"encyclopedia: {len(groups)} texts fit, two copies in one line for both words in {sum(d == 2 for d, _ in groups)}")
    groups = [g for _, g in groups[:n]]
    rng.shuffle(groups)
    return groups


def natural_part():
    """Older natural questions: no kept-out word anywhere, and every (word, lines) again equally often with 0, 1, 2, 3."""
    boxes = defaultdict(list)
    for f, cap in [("reasoning_v6_short", 20), ("reasoning_fair", 10)]:
        here = defaultdict(list)
        for ex in load(f"output/{f}/train.jsonl"):
            if not held_out & (set(tokens("\n".join(story_lines(ex["prompt"])))) | {asked_word(ex["prompt"])}):
                here[asked_word(ex["prompt"]), len(story_lines(ex["prompt"])), ex["answer"]].append(ex)
        for w, k in {key[:2] for key in here}:
            size = min(cap, *(len(here[w, k, c]) for c in range(4)))
            for c in range(4):
                boxes[f] += here[w, k, c][:size]
    return boxes["reasoning_v6_short"] + boxes["reasoning_fair"]


# mixing real and made-up words in one story would show which ones are made up, so a story uses one list only
known = set(real) | asked_before | set(train_words)
wiki = other_style(500, known)
wiki_1 = [q for g in wiki[:250] for q in g]                         # the old wording
wiki_2 = [reword(q, TEST_WORDINGS) for g in wiki[250:] for q in g]  # other texts, other wordings
wiki_words = {asked_word(q["prompt"]) for q in wiki_1 + wiki_2}
held_out |= wiki_words                                              # the encyclopedia words stay out of the training too
renamed = make(350_000, 1_700_000, a.n_stories, [train_words] * 3 + [train_fake], capitals=0.2, avoid=held_out)
natural = [reword(q, TRAIN_WORDINGS) for q in natural_part()]
files = {"train": renamed + natural,
         "dev": make(1_700_000, 1_760_000, 250, [dev_words]),                                     # new words: picks the best model
         "test_new_words": make(1_800_000, 1_860_000, 500, [test_words], counts=lambda: (1, 2, 3)),
         "test_made_up": make(1_860_000, 1_920_000, 250, [test_fake], counts=lambda: (1, 2, 3)),
         "test_capitals": make(1_920_000, 1_980_000, 250, [test_words], counts=lambda: (1, 2, 3), capitals=1.0),
         "test_4_and_5": make(1_980_000, 2_100_000, 250, [test_words], counts=lambda: (3, 4, 5)),
         "test_new_wording": make(1_800_000, 1_860_000, 250, [test_words], counts=lambda: (1, 2, 3), wordings=TEST_WORDINGS),
         "test_other_style": wiki_1, "test_all_different": wiki_2}
print(f"training: {len(renamed)} questions on renamed stories + {len(natural)} natural questions")
for name, qs in files.items():
    rng.shuffle(qs)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")
    print(f"{name:15s} {len(qs):7d} questions  answers {dict(sorted(Counter(q['answer'] for q in qs).items()))}  {len({asked_word(q['prompt']) for q in qs})} words")
json.dump({"test_words": test_words, "dev_words": dev_words, "test_made_up": test_fake, "encyclopedia_words": sorted(wiki_words)}, open(out / "kept_out_words.json", "w"))
sizes = [(q["prompt"].count("\n") - 1, len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False))) for q in files["train"]]
print("training: lines", dict(sorted(Counter(n for n, _ in sizes).items())), " tokens: average", sum(t for _, t in sizes) // len(sizes), "longest", max(t for _, t in sizes))
for q in files["train"][:1] + files["test_all_different"][:1]:
    print("\n" + q["prompt"] + q["completion"])
print("DONE")
