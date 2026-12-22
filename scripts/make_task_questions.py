#!/usr/bin/env python3
r"""MoE data, three new reasoning tasks (plan v3, tasks B, C and D). Data only.

  where     2 objects, 3 places, 3 to 5 moves. "Where is the ball?"         steps: line 1: ball box. line 2: ball bag.
  who       3 or 4 people, 2 or 3 clues.       "Who is the tallest?"        steps: Ben < Ann. Ann < Cal. order: Ben < Ann < Cal.
  wordmath  2 or 3 changes, numbers 0 to 15.   "How many apples does Sam have?"   steps: start 3. 3 + 2 = 5. 5 - 1 = 4.

Against shortcuts:
  - test and dev use names, objects, places and things that NO training question of any task uses
    (and the names never appear in the base stories either)
  - every simple rule that does not reason (last place said, first name said, last number ...) is kept near guessing:
    a question is only taken when it keeps every rule under its limit
  - word math: no test sum is in training, not even as the start of a longer one
  - break-it tests: change one thing, and the answer must follow (or must stay)

usage (CPU, about a minute each, the three can run at the same time):
  .venv\Scripts\python.exe scripts\make_task_questions.py --task where --out output\task_where_v1
"""
import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

# ---------- words: training / dev / test never share any ----------
NAMES = {"train": "Tim Lily Sam Mia Ben Max Sue Tom Anna Lucy Jack Kate Amy Bob Jane Ellie Zoe Mike Sara Leo Ella Jake Emma Joe "
                  "Dan Rose Nina Fred Molly Ann Pip Kim Lola Sophie Tara Ned Jill Owen Ruby Mark".split(),
         "dev": "Alder Anouk Anselm Bodhi Brisa Calla Cato Corin Dagny Edda".split(),
         "test": "Elio Elko Emrys Enzo Faro Galen Gideon Greer Hester Hollis Idris Ilse Ines Ivo Jarek Joss Knox Linnea Lorne Osric".split()}
OBJECTS = {"train": "ball cup key book hat toy sock coin apple spoon shoe ring doll pen map card brush shell stone leaf feather "
                    "bell button kite drum flute whistle crayon candle scarf glove marble pebble acorn".split(),
           "dev": "wrench lantern medal ticket anchor".split(),
           "test": "goblet thimble chisel trowel locket token ladle bead whisk compass".split()}
PLACES = {"train": "box bag basket drawer cupboard jar bowl pocket bucket tent closet sink chest nest shelf barrel tub vase pot "
                   "trunk cabinet attic tray bin wardrobe".split(),
          "dev": "teapot pouch pantry shed".split(),
          "test": "hatbox satchel hamper canister locker cellar hutch cauldron crate kettle".split()}
THINGS = {"train": "apples cookies stickers marbles crayons balloons shells stones cards coins flowers buttons toys books grapes "
                   "cherries berries acorns feathers ribbons pebbles muffins lemons olives".split(),
          "dev": "cupcakes candies stamps beads".split(),
          "test": "figs kiwis walnuts pretzels badges plums pencils radishes".split()}
QUALITY = [("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
           ("faster", "slower", "fastest", "slowest")]
WORDING = {"where": (["Where is the {}?", "Where is the {} now?", "Where is the {} at the end?"], ["In which place is the {} after all this?"]),
           "who": (["Who is the {}?", "Who is {} of them all?"], ["Which one of them is the {}?"]),
           "wordmath": (["How many {} does {} have?", "How many {} does {} have now?"], ["What number of {} does {} end up with?"])}

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, choices=["where", "who", "wordmath"])
ap.add_argument("--out", required=True)
ap.add_argument("--n_train", type=int, default=40000)
ap.add_argument("--seed", type=int, default=1)
a_ = ap.parse_args()
out = Path(a_.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty. Old data is kept: choose a new --out.")
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(a_.seed)
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
n_tokens = lambda q: len(tok.encode(q["prompt"] + q["completion"], add_special_tokens=False)) + 2


def make_question(lines, question, steps, answer, **more):
    prompt = "".join(f"{i}. {s}\n" for i, s in enumerate(lines, 1)) + f"Question: {question}\n"
    return {"prompt": prompt, "completion": f"<think> {steps} </think> Answer: {answer}", "answer": answer, "task": a_.task, **more}


# ---------- B: where is it ----------
def where(words, n_moves, wording):
    names, objs, places = rng.sample(words["names"], 2), rng.sample(words["objects"], 2), rng.sample(words["places"], 3)
    story = []                                                     # (text, object moved or None, its new place)
    for o in rng.sample(objs, 2):
        story.append((f"{rng.choice(names)} puts the {o} in the {rng.choice(places)}.", o, None))
        story[-1] = (story[-1][0], o, story[-1][0].split()[-1][:-1])
    at = {o: p for _, o, p in story}
    for _ in range(n_moves):
        o = rng.choice(objs)
        new = rng.choice([p for p in places if p != at[o]])
        p = rng.choice(names)
        story.append((rng.choice([f"{p} moves the {o} to the {new}.", f"{p} takes the {o} out of the {at[o]} and puts it in the {new}.",
                                  f"{p} puts the {o} in the {new}."]), o, new))
        at[o] = new
    events = [(o, p) for _, o, p in story]
    for _ in range(rng.choice([0, 0, 1, 2])):                      # lines that change nothing, one names a place
        p = rng.choice(names)
        story.insert(rng.randint(2, len(story)), (rng.choice([f"{p} smiles.", f"{p} sits down.", f"{p} looks at the {rng.choice(places)}."]), None, None))
    asked = rng.choice(objs)
    where_now, steps = None, []
    for i, (_, o, p) in enumerate(story, 1):
        if o == asked:
            where_now = p
        steps.append(f"line {i}: {asked} {where_now or 'none'}.")
    lines = [t for t, _, _ in story]
    said = [w.strip(".") for t in lines for w in t.split() if w.strip(".") in places]
    rules = {"last place said": said[-1], "most said place": Counter(said).most_common(1)[0][0], "first place said": said[0],
             "last move of any object": events[-1][1], "where it was first put": next(p for o, p in events if o == asked)}
    return make_question(lines, rng.choice(wording).format(asked), " ".join(steps), where_now, rules=rules,
                         uses=[*names, *objs, *places], asked=asked)


# ---------- C: who is first ----------
def who(words, n_people, wording):
    names = rng.sample(words["names"], n_people)                   # from least to most
    more, less, most, least = rng.choice(QUALITY)
    clues = []
    for low, high in zip(names, names[1:]):
        clues.append((low, high, f"{high} is {more} than {low}." if rng.random() < 0.5 else f"{low} is {less} than {high}."))
    rng.shuffle(clues)
    lines = [c[2] for c in clues]
    if rng.random() < 0.3:
        lines.insert(rng.randint(0, len(lines)), f"{rng.choice(names)} {rng.choice(['likes to read', 'plays in the park', 'has a red hat'])}.")
    ask_top = rng.random() < 0.5
    answer = names[-1] if ask_top else names[0]
    steps = " ".join(f"{low} < {high}." for low, high, _ in clues) + " order: " + " < ".join(names) + "."
    said = [w.strip(".") for s in lines for w in s.split() if w.strip(".") in names]
    once = [n for n in said if said.count(n) == 1]
    word = more if ask_top else less
    first_clue = next((c for c in clues if word in c[2]), None)
    rules = {"first name said": said[0], "last name said": said[-1], "most said name": Counter(said).most_common(1)[0][0],
             "first name of the last clue": clues[-1][2].split()[0], "a name said once": rng.choice(once),
             "first name of a clue with the same word": first_clue[2].split()[0] if first_clue else said[0]}
    return make_question(lines, rng.choice(wording).format(most if ask_top else least), steps, answer, rules=rules, uses=names)


# ---------- D: word math ----------
def wordmath(words, n_changes, wording, chain=None):
    a, b = rng.sample(words["names"], 2)
    thing = rng.choice(words["things"])
    if chain:
        n_changes = len(chain) - 1
    start = chain[0] if chain else rng.randint(0, 9)
    have = {a: start, b: rng.randint(0, 9)}
    lines = [f"{a} has {have[a]} {thing}.", f"{b} has {have[b]} {thing}."]
    rng.shuffle(lines)
    ops, gifts, steps = [], [], [f"start {start}."]
    while len(ops) < n_changes:
        if rng.random() < 0.3:                                     # a decoy: only b changes
            n = rng.randint(1, 5)
            if have[b] + n <= 15 and (rng.random() < 0.5 or have[b] < n):
                lines.append(f"{b} finds {n} more {thing}.")
                have[b] += n
            elif have[b] >= n:
                lines.append(f"{b} loses {n} {thing}.")
                have[b] -= n
            continue
        n = chain[1 + len(ops)] if chain else rng.choice([1, -1]) * rng.randint(1, 9)
        if not 0 <= have[a] + n <= 15:
            if chain:
                return None
            continue
        k, gift = abs(n), False
        if n > 0:
            options = [f"{a} finds {k} more {thing}.", f"{a} buys {k} more {thing}."]
            if have[b] >= k:
                options.append(f"{b} gives {a} {k} {thing}.")
            text = rng.choice(options)
            if text.startswith(f"{b} gives"):
                have[b] -= k
                gift = True
        else:
            text = rng.choice([f"{a} loses {k} {thing}.", f"{a} drops {k} {thing}."] + ([f"{a} gives {k} {thing} to {b}."] if have[b] + k <= 15 else []))
            if text.endswith(f"to {b}."):
                have[b] += k
        steps.append(f"{have[a]} {'+' if n > 0 else '-'} {k} = {have[a] + n}.")
        have[a] += n
        ops.append(n)
        gifts.append(gift)
        lines.append(text)
    numbers = [int(w) for t in lines for w in t.replace(".", "").split() if w.isdigit()]
    rules = {"last number": numbers[-1], "first number": numbers[0], "biggest number": max(numbers), "sum of all numbers": sum(numbers),
             "the other person's number": have[b], "only adding": start + sum(map(abs, ops)),
             "'gives' always takes away": start + sum(-o if g else o for o, g in zip(ops, gifts))}
    return make_question(lines, rng.choice(wording).format(thing, a), " ".join(steps), have[a], rules=rules, uses=[a, b, thing],
                         chain=[start, *ops])


def words_for(split):
    return {"names": NAMES[split], "objects": OBJECTS[split], "places": PLACES[split], "things": THINGS[split]}


SIZES = {"where": ([3, 4, 5], [6, 7]), "who": ([3, 3, 4], [5]), "wordmath": ([2, 3], [4])}
make = {"where": where, "who": who, "wordmath": wordmath}[a_.task]


def pick(n, split, sizes, wording, seen, limit=0.45, chains=None):
    """n questions. A question is only taken when no rule that does not reason gets above its share."""
    chosen, hits, answers, tries = [], Counter(), Counter(), 0
    while len(chosen) < n:
        tries += 1
        assert tries < 400 * n + 10000, f"cannot fill {split}: only {len(chosen)} of {n}"
        q = make(words_for(split), rng.choice(sizes), wording, *([rng.choice(chains)] if chains else []))
        if q is None or q["prompt"] in seen or n_tokens(q) > 500:
            continue
        right = [r for r, v in q["rules"].items() if v == q["answer"] and r != "a name said once"]   # that one is a coin toss
        share = {"where": 1 / 3, "who": None, "wordmath": 1 / 16}[a_.task]
        cap = limit if a_.task == "who" else share + (0.04 if a_.task == "where" else 0.07)
        if any(hits[r] + 1 > cap * (len(chosen) + 1) + 3 for r in right):
            continue
        if a_.task == "wordmath" and answers[q["answer"]] + 1 > (len(chosen) + 1) / 16 + 3:
            continue
        seen.add(q["prompt"])
        chosen.append(q)
        hits.update(right)
        answers[q["answer"]] += 1
    return chosen


def write(name, questions):
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    longest = max(map(n_tokens, questions))
    print(f"{name:20s} {len(questions):6d} questions, longest {longest} tokens", flush=True)


train_wording, test_wording = WORDING[a_.task]
normal, stretch = SIZES[a_.task]
seen, files = set(), {}
chains = None
if a_.task == "wordmath":                                          # the sums of dev and test are picked first
    every = set()
    for _ in range(200000):
        q = wordmath(words_for("train"), rng.choice([2, 3, 4]), train_wording)
        if q:
            every.add(tuple(q["chain"]))
    every = sorted(every)
    rng.shuffle(every)
    kept = set(every[: len(every) // 5])                           # one in five sums never appears in training
    chains = sorted(kept)
    dev_chains, test_chains = chains[: len(chains) // 4], chains[len(chains) // 4:]
    train_chains = [c for c in every[len(every) // 5:] if not any(c[:k] in kept for k in range(3, len(c) + 1))]
files["dev"] = pick(500, "dev", normal, train_wording, seen, chains=[c for c in dev_chains if len(c) <= 4] if chains else None)
files["test"] = pick(1000, "test", normal, train_wording, seen, chains=[c for c in test_chains if len(c) <= 4] if chains else None)
files["test_new_wording"] = pick(500, "test", normal, test_wording, seen, chains=[c for c in test_chains if len(c) <= 4] if chains else None)
files["test_longer"] = pick(500, "test", stretch, train_wording, seen, chains=[c for c in test_chains if len(c) == 5] if chains else None)
files["train"] = pick(a_.n_train, "train", normal, train_wording, seen, chains=[c for c in train_chains if len(c) <= 4] if chains else None)
files["test_familiar_words"] = pick(500, "train", normal, train_wording, seen, chains=[c for c in test_chains if len(c) <= 4] if chains else None)

# ---------- break-it tests: change one thing in a test question ----------
changes = []
for q in files["test"][:300]:
    lines = [s.split(". ", 1)[1] for s in q["prompt"].split("\n")[:-2]]
    question = q["prompt"].split("\n")[-2][len("Question: "):]
    if a_.task == "where":
        o = q["asked"]
        other = q["uses"][3] if o == q["uses"][2] else q["uses"][2]
        new = rng.choice([p for p in q["uses"][4:] if p != q["answer"]])
        for kind, more, answer in [("move it once more", f"{q['uses'][0]} moves the {o} to the {new}.", new),
                                   ("move the other object", f"{q['uses'][1]} moves the {other} to the {new}.", q["answer"])]:
            steps = q["completion"].split(" </think>")[0][len("<think> "):] + f" line {len(lines) + 1}: {o} {answer}."
            changes.append(make_question(lines + [more], question, steps, answer, change=kind, before=q["answer"], asked=o))
    if a_.task == "who":
        pairs = [s for s in q["completion"].split(" order:")[0][len("<think> "):].split(". ") if " < " in s]
        clue_lines = [i for i, s in enumerate(lines) if " than " in s]
        mixed = lines[:]
        order = rng.sample(clue_lines, len(clue_lines))
        for i, j in zip(clue_lines, order):
            mixed[i] = lines[j]
        steps = " ".join(f"{lines[j].split()[0]} < {lines[j].split()[-1][:-1]}." if any(w in lines[j] for w in ("shorter", "younger", "slower"))
                         else f"{lines[j].split()[-1][:-1]} < {lines[j].split()[0]}." for j in order)
        order_text = q["completion"].split("order: ")[1].split(".")[0]
        changes.append(make_question(mixed, question, f"{steps} order: {order_text}.", q["answer"], change="clues in another order", before=q["answer"]))
        names = order_text.split(" < ")
        for (more, less, most, least) in QUALITY:
            if most in question or least in question:
                flipped = question.replace(most, "\0").replace(least, most).replace("\0", least)
                answer = names[0] if q["answer"] == names[-1] else names[-1]
                changes.append(make_question(lines, flipped, q["completion"].split(" </think>")[0][len("<think> "):], answer,
                                             change="ask the other end", before=q["answer"]))
    if a_.task == "wordmath":
        first = next(i for i, s in enumerate(lines) if s.startswith(q["uses"][0] + " has "))
        start = int(lines[first].split()[2])
        for d in (1, -1):
            new_start = start + d
            values = [new_start] + [new_start + sum(q["chain"][1:k + 1]) for k in range(1, len(q["chain"]))]
            if 0 <= new_start <= 9 and all(0 <= v <= 15 for v in values):
                changed = lines[:]
                changed[first] = lines[first].replace(f" has {start} ", f" has {new_start} ")
                steps = f"start {new_start}. " + " ".join(f"{values[k]} {'+' if o > 0 else '-'} {abs(o)} = {values[k + 1]}." for k, o in enumerate(q["chain"][1:]))
                changes.append(make_question(changed, question, steps, values[-1], change=f"start {d:+d}", before=q["answer"]))
                break
write("test_changes", changes)
for name, qs in files.items():
    write(name, qs)
json.dump({k: v for k, v in [("names", NAMES), ("objects", OBJECTS), ("places", PLACES), ("things", THINGS)]}, open(out / "words.json", "w"), indent=1)
print(files["train"][0]["prompt"] + files["train"][0]["completion"])
print(files["test"][0]["prompt"] + files["test"][0]["completion"])
print("DONE")
