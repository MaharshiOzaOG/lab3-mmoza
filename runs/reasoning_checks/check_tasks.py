r"""Checks of the where / who / wordmath data (CPU, under a minute). Own code: it reads the English text back and
works out every step and answer again, without anything from the maker.

usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_tasks.py output\task_where_v1 output\task_who_v1 output\task_wordmath_v1
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
size = lambda q: len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False)) + 2


def parts(q):
    lines = [s.split(". ", 1)[1] for s in q["prompt"].split("\n")[:-2]]
    question = q["prompt"].split("\n")[-2][len("Question: "):]
    m = re.fullmatch(r"<think> (.*) </think> Answer: (\S+)", q["completion"], re.S)
    return lines, question, m[1], m[2]


def solve_where(lines, question):
    asked = re.search(r"the (\w+)", question)[1]
    at, steps = None, []
    for i, s in enumerate(lines, 1):
        m = re.fullmatch(r"\w+ (?:puts|moves) the (\w+) (?:in|to) the (\w+)\.", s) or re.fullmatch(r"\w+ takes the (\w+) out of the \w+ and puts it in the (\w+)\.", s)
        if m and m[1] == asked:
            at = m[2]
        steps.append(f"line {i}: {asked} {at or 'none'}.")
    places = [w for s in lines for w in re.findall(r"the (\w+)", s) if w not in re.findall(r"(?:puts|moves|takes) the (\w+)", " ".join(lines))]
    first_put = next(re.search(r"(?:in|to) the (\w+)\.$", s)[1] for s in lines if re.search(rf"the {asked} ", s))
    moves = [re.findall(r"the (\w+)\.$", s)[0] for s in lines if re.search(r" (?:puts|moves) ", s)]
    rules = {"last place said": places[-1], "most said place": Counter(places).most_common(1)[0][0], "first place said": places[0],
             "last move of any object": moves[-1], "where it was first put": first_put}
    return " ".join(steps), at, rules


LESS = ("shorter", "younger", "slower")


def solve_who(lines, question):
    pairs = []
    for s in lines:
        m = re.fullmatch(r"(\w+) is (\w+) than (\w+)\.", s)
        if m:
            pairs.append((m[1], m[3]) if m[2] in LESS else (m[3], m[1]))     # (less, more)
    names = {n for p in pairs for n in p}
    order = []
    while len(order) < len(names):                                 # the one nobody is below, then the next ...
        order.append(next(n for n in sorted(names - set(order)) if not any(h == n and l not in order for l, h in pairs)))
    top = not any(w in question for w in ("shortest", "youngest", "slowest"))
    said = [w for s in lines for w in re.findall(r"[A-Z]\w+", s) if w in names]
    rules = {"first name said": said[0], "last name said": said[-1], "most said name": Counter(said).most_common(1)[0][0],
             "first name of the last clue": [s for s in lines if " than " in s][-1].split()[0]}
    return " ".join(f"{l} < {h}." for l, h in pairs) + " order: " + " < ".join(order) + ".", order[-1] if top else order[0], rules


def solve_wordmath(lines, question):
    thing, who = re.fullmatch(r"(?:How many|What number of) (\w+) does (\w+) (?:have|have now|end up with)\?", question).groups()
    have, steps = {}, []
    for s in lines:
        words = s[:-1].split()
        if words[1] == "has":
            have[words[0]] = int(words[2])
            if words[0] == who:
                steps.append(f"start {have[who]}.")
            continue
        if words[1] == "gives" and words[2] in have and words[2] != words[3]:     # "Ben gives Sam 3 x."
            moves = [(words[0], -int(words[3])), (words[2], int(words[3]))]
        elif words[1] == "gives":                                                # "Sam gives 3 x to Ben."
            moves = [(words[0], -int(words[2])), (words[-1], int(words[2]))]
        else:
            n = int(next(w for w in words if w.isdigit()))
            moves = [(words[0], n if words[1] in ("finds", "buys") else -n)]
        for p, n in moves:
            if p == who:
                steps.append(f"{have[p]} {'+' if n > 0 else '-'} {abs(n)} = {have[p] + n}.")
            have[p] += n
            assert 0 <= have[p], s
    numbers = [int(w) for w in re.findall(r"\d+", " ".join(lines))]
    other = next(p for p in have if p != who)
    rules = {"last number": numbers[-1], "first number": numbers[0], "biggest number": max(numbers), "sum of all numbers": sum(numbers),
             "the other person's number": have[other]}
    return " ".join(steps), have[who], rules


bad, report = Counter(), {}
for folder in map(Path, sys.argv[1:]):
    files = {f.stem: [json.loads(x) for x in open(f, encoding="utf-8")] for f in sorted(folder.glob("*.jsonl"))}
    task = files["train"][0]["task"]
    solve = {"where": solve_where, "who": solve_who, "wordmath": solve_wordmath}[task]
    words = json.load(open(folder / "words.json"))
    held = {w.lower() for kind in words.values() for split in ("dev", "test") for w in kind[split]}
    print(f"\n===== {task}: {folder}")
    train_text = Counter(w.lower() for q in files["train"] for w in re.findall(r"[A-Za-z]+", q["prompt"]))
    print("held-out words (dev + test) inside training questions:", sum(train_text[w] for w in held))
    train_prompts = {q["prompt"] for q in files["train"]}
    train_stories = {q["prompt"].rsplit("Question:", 1)[0] for q in files["train"]}
    print(f"{'file':22s} {'n':>5s} {'wrong':>6s} {'same q':>7s} {'same story':>10s} {'tokens':>7s}   rules that do not reason (right answers)")
    for name, qs in files.items():
        wrong = 0
        rule_right = Counter()
        for q in qs:
            lines, question, steps, answer = parts(q)
            my_steps, my_answer, rules = solve(lines, question)
            if my_steps != steps or str(my_answer) != answer or str(q["answer"]) != answer:
                wrong += 1
                if wrong <= 2:
                    print("   WRONG:", q["prompt"], q["completion"], "| mine:", my_steps, my_answer)
            rule_right.update(r for r, v in rules.items() if str(v) == answer)
        bad[f"{task} wrong"] += wrong
        same = sum(q["prompt"] in train_prompts for q in qs) if name != "train" else len(qs) - len(train_prompts)
        story = sum(q["prompt"].rsplit("Question:", 1)[0] in train_stories for q in qs) if name != "train" else 0
        bad[f"{task} same question"] += same if name != "test_changes" else 0
        print(f"{name:22s} {len(qs):5d} {wrong:6d} {same:7d} {story:10d} {max(map(size, qs)):7d}   " +
              ", ".join(f"{r} {c / len(qs):.0%}" for r, c in rule_right.most_common()))
        report[(task, name)] = len(qs)
    answers = Counter(q["answer"] for q in files["test"])
    print("test answers:", dict(sorted(answers.items(), key=str)))
    if task == "wordmath":
        chains = lambda d: {tuple(q["chain"]) for q in d}
        train_chains = chains(files["train"])
        prefixes = {c[:k] for c in train_chains for k in range(3, len(c) + 1)}
        for name in files:
            if name not in ("train", "test_familiar_words", "test_changes"):
                hit = sum(tuple(q["chain"]) in prefixes for q in files[name])
                print(f"{name}: sums also in training (whole or as the start of a longer one): {hit}")
                bad["wordmath sum in training"] += hit
print("\nPROBLEMS:", {k: v for k, v in bad.items() if v} or "none")
print("DONE")
