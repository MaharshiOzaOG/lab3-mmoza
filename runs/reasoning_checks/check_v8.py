r"""Checks of the v8 counting questions (CPU, about a minute): right answers, nothing leaked, no shortcut.
usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_v8.py output\reasoning_v8
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

folder = Path(sys.argv[1])
files = {f.stem: [json.loads(x) for x in open(f, encoding="utf-8")] for f in sorted(folder.glob("*.jsonl"))}
train = files.pop("train")
kept_out = json.load(open(folder / "kept_out_words.json"))
word = lambda ex: re.search(r'\nQuestion: .* the word "([a-z]+)"', ex["prompt"]).group(1)
text = lambda ex: ex["prompt"].split("\nQuestion:")[0]
story = lambda ex: [s.split(". ", 1)[1] for s in text(ex).split("\n")]
steps = lambda ex: [int(c) for c in re.findall(r"has (\d+)", ex["completion"])]


def letters_only(s):                                               # another way to split words than the maker uses
    return "".join(c if c.isalnum() or c == "_" else " " for c in s.lower()).split()


wrong = sum([letters_only(s).count(word(ex)) for s in story(ex)] != steps(ex) or sum(steps(ex)) != ex["answer"] for d in [train, *files.values()] for ex in d)
print(f"{len(train)} training questions, {sum(map(len, files.values()))} dev and test questions")
print("wrong answers or steps:", wrong)

asked = {word(ex) for ex in train}
inside = {w for ex in train for w in letters_only(text(ex))}
for name, words in kept_out.items():
    print(f"kept-out {name}: asked in training {len(set(words) & asked)}, inside a training story {len(set(words) & inside)}, of {len(words)}")
train_stories = {text(ex) for ex in train}
three = {tuple(s[i:i + 3]) for s in map(story, train) for i in range(len(s) - 2)}

usual, by_word = Counter(), defaultdict(Counter)
for ex in train:
    by_word[word(ex)][ex["answer"]] += 1
stories = defaultdict(list)
for ex in train:
    stories[text(ex)].append(ex["answer"])
common = {w for w, c in Counter(w for t in stories for w in set(letters_only(t))).items() if c >= 0.002 * len(stories)}
score = lambda d, rule: f"{sum(rule(ex) == ex['answer'] for ex in d) / len(d):.1%}".rjust(8)


def most_repeated_odd(ex):                                         # the audit's trick
    odd = Counter(w for w in letters_only(text(ex)) if w not in common and not w.isdigit())
    return max(odd.values(), default=0) if ex["answer"] > 0 else 0


best = lambda d: Counter(ex["answer"] for ex in d).most_common(1)[0][0]
RULES = {"always the same answer": lambda d: (lambda ex, b=best(d): b), "the word's usual answer in training": lambda d: (lambda ex: by_word[word(ex)].most_common(1)[0][0] if by_word[word(ex)] else 0),
         "word there or not, then best guess": lambda d: (lambda ex, b=best([e for e in d if e['answer']]): b if ex["answer"] else 0),
         "there, then most repeated odd word": lambda d: most_repeated_odd,
         "in how many lines (yes or no)": lambda d: (lambda ex: sum(c > 0 for c in steps(ex)))}
print("\nSHORTCUTS: score of a trick that does not really count")
print(" " * 38 + "".join(n.replace("test_", "")[:13].rjust(14) for n in files))
for title, rule in RULES.items():
    print(f"{title:38s}" + "".join(score(d, rule(d)).rjust(14) for d in files.values()))
print(f"{'questions':38s}" + "".join(str(len(d)).rjust(14) for d in files.values()))
print(f"{'story also in training':38s}" + "".join(str(sum(text(ex) in train_stories for ex in d)).rjust(14) for d in files.values()))
print(f"{'3 same lines as in training':38s}" + "".join(str(sum(any(tuple(story(ex)[i:i + 3]) in three for i in range(len(story(ex)) - 2)) for ex in d)).rjust(14) for d in files.values()))
print(f"{'asked word also asked in training':38s}" + "".join(str(sum(word(ex) in asked for ex in d)).rjust(14) for d in files.values()))
print(f"{'asked word inside a training story':38s}" + "".join(str(sum(word(ex) in inside for ex in d)).rjust(14) for d in files.values()))
print("DONE")
