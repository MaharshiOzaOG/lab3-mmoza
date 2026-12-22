r"""Two checks of the dev and test questions (CPU, under a minute):
  1. overlap: does a dev or test story also appear in the training questions?
  2. shortcuts: how many can be answered WITHOUT counting? Each rule learns from the training questions.
usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_dev_questions.py output\reasoning_fair
"""
import json
import re
import sys
from collections import Counter, defaultdict

folder = sys.argv[1]
load = lambda f: [json.loads(x) for x in open(f, encoding="utf-8")]
story = lambda ex: [s.split(". ", 1)[1] for s in ex["prompt"].split("\nQuestion:")[0].split("\n")]
word = lambda ex: re.search(r'\nQuestion: .* the word "([a-z]+)"', ex["prompt"]).group(1)
threes = lambda s: {tuple(s[i:i + 3]) for i in range(len(s) - 2)}
per_line = lambda ex: [int(c) for c in re.findall(r"has (\d+)", ex["completion"])]
truly = lambda ex: [len(re.findall(rf"\b{word(ex)}\b", s.lower())) for s in story(ex)]

train, dev, test = (load(f"{folder}/{s}.jsonl") for s in ("train", "dev", "test"))
earlier = load("output/reasoning/train.jsonl")                          # the first SFT model trained on these
seen = train + earlier
print(f"{folder}: {len(train)} training questions (+ {len(earlier)} from the first SFT), {len(dev)} dev, {len(test)} test")

prompts, stories = {ex["prompt"] for ex in seen}, {tuple(story(ex)) for ex in seen}
three = set().union(*(threes(story(ex)) for ex in seen))
for name, data in [("dev", dev), ("test", test)]:
    print(f"\n1. OVERLAP of {name} with training")
    print(f"   same question:              {sum(ex['prompt'] in prompts for ex in data)} of {len(data)}")
    print(f"   same story:                 {sum(tuple(story(ex)) in stories for ex in data)} of {len(data)}")
    print(f"   3 same lines in a row:      {sum(bool(threes(story(ex)) & three) for ex in data)} of {len(data)}")
    print(f"   answer or a step is wrong:  {sum(per_line(ex) != truly(ex) or sum(truly(ex)) != ex['answer'] for ex in data)} of {len(data)}")

RULES = {"the word": word,
         "the word + number of lines": lambda ex: (word(ex), len(story(ex))),
         "lines + story length": lambda ex: (len(story(ex)), len(ex["prompt"]) // 25),
         "is the word there at all": lambda ex: ex["answer"] > 0,
         "is the word there + lines + length": lambda ex: (ex["answer"] > 0, len(story(ex)), len(ex["prompt"]) // 25)}
for name, data in [("dev", dev), ("test", test)]:
    print(f"\n2. SHORTCUTS on {name}: score of a guess that only knows ...   (pure guessing: {1 / len({ex['answer'] for ex in train}):.1%})")
    for title, key in RULES.items():
        table = defaultdict(Counter)
        for ex in train:
            table[key(ex)][ex["answer"]] += 1
        print(f"   {title:38s} {sum(table[key(ex)].most_common(1)[0][0] == ex['answer'] if key(ex) in table else 0 for ex in data) / len(data):.1%}")
    print(f"   {'which lines have the word (yes or no)':38s} {sum(sum(c > 0 for c in per_line(ex)) == ex['answer'] for ex in data) / len(data):.1%}")
print("DONE")
