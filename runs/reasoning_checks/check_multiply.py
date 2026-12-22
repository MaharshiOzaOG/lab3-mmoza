r"""Checks of the multiplication questions (CPU). Own code: nothing is taken from the maker.
usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_multiply.py output\multiply_v1
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

folder = Path(sys.argv[1])
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
files = {f.relative_to(folder).as_posix()[:-6]: [json.loads(x) for x in open(f, encoding="utf-8")] for f in sorted(folder.rglob("*.jsonl"))}
train = [q for n, d in files.items() if n.endswith("/train") for q in d]
tests = {n: d for n, d in files.items() if "/train" not in n}
numbers = lambda q: tuple(map(int, re.fullmatch(r"Question: (\d+) x (\d+) = \?\n", q["prompt"]).groups()))


def mistakes(q):
    """Reads the written steps back and recalculates each one with Python."""
    a, b = numbers(q)
    m = re.fullmatch(r"<think> (.*) </think> Answer: (\d+)", q["completion"], re.S)
    if not m or int(m[2]) != a * b or q["answer"] != a * b:
        return ["answer"]
    bad, lines = [], m[1].split("\n")
    shifted = []
    for i, (line, d) in enumerate(zip(lines, str(b)[::-1])):
        r = re.fullmatch(r"row (\d): (.*) row (\d+)(?: then (0+) -> (\d+))?\.", line)
        facts = re.findall(r"(\d)x(\d)=(\d+)(?:\+(\d)=(\d+))? w(\d) c(\d)\.", r[2])
        carry = 0
        if r[1] != d or len(facts) != len(str(a)) or " ".join(re.findall(r"\dx\d=\S+ w\d c\d\.", r[2])) != r[2]:
            bad.append("row shape")
        for (x, y, p, plus, t, w, c), digit in zip(facts, str(a)[::-1]):
            total = int(p) + carry
            if x != digit or y != d or int(p) != int(x) * int(y) or int(plus or 0) != carry or int(t or p) != total or int(w) != total % 10 or int(c) != total // 10:
                bad.append("times step")
            carry = total // 10
        if int(r[3]) != a * int(d) or (i and (r[4] != "0" * i or int(r[5]) != a * int(d) * 10 ** i)) or (not i and r[4]):
            bad.append("row result")
        shifted.append(a * int(d) * 10 ** i)
    if len(b_ := str(b)) > 1:
        r = re.fullmatch(r"add: ([\d +]+)\. (.*) = (\d+)\.", lines[len(b_)])
        if [int(x) for x in r[1].split(" + ")] != shifted or int(r[3]) != a * b:
            bad.append("add line")
        cols, carry = re.findall(r"col (\d): ([\d+]+)=(\d+) w(\d) c(\d)\.", r[2]), 0
        if len(cols) != len(str(max(shifted))) or " ".join(re.findall(r"col \d: \S+ w\d c\d\.", r[2])) != r[2]:
            bad.append("columns missing")
        for i, (n, parts, t, w, c) in enumerate(cols):
            want = [s // 10 ** i % 10 for s in shifted] + ([carry] if carry else [])
            if int(n) != i + 1 or [int(x) for x in parts.split("+")] != want or int(t) != sum(want) or int(w) != sum(want) % 10 or int(c) != sum(want) // 10:
                bad.append("column")
            carry = sum(want) // 10
    if len(lines) != len(b_) + (len(b_) > 1):
        bad.append("extra line")
    return bad


everything = train + [q for d in tests.values() for q in d]
bad = Counter(x for q in everything for x in mistakes(q))
print(f"{len(train)} training, {sum(map(len, tests.values()))} dev and test questions")
print("wrong answers or steps:", sum(bad.values()), dict(bad))
print("the check itself finds a planted mistake:", bool(mistakes({**train[-1], "completion": re.sub(r"c(\d)\.", lambda m: f"c{(int(m[1]) + 1) % 10}.", train[-1]["completion"], count=1)})))

pairs = {numbers(q) for q in train}
rows = {(a, int(d)) for a, b in pairs for d in str(b)}
held = {numbers(q) for d in tests.values() for q in d}
print("same pair twice in training:", len(train) - len(pairs))
print("test/dev pairs in training, same order:", len(held & pairs), " other order:", len({(b, a) for a, b in held} & pairs), " hidden as a row:", len((held | {(b, a) for a, b in held}) & rows))
sp = lambda n: 70 <= n <= 79 or 900 <= n <= 999 or "55" in str(n)
print("held-out numbers in training questions:", sum(sp(a) or sp(b) for a, b in pairs))
dev = {frozenset(numbers(q)) for n, d in tests.items() if n.endswith("/dev") for q in d}
print("dev pairs also in a test:", len(dev & {frozenset(numbers(q)) for n, d in tests.items() if not n.endswith("/dev") for q in d}))
facts = Counter(f for q in train for f in re.findall(r"(\dx\d)=", q["completion"]))
print(f"times-table facts seen in training: {len(facts)} (100 with zeros), rarest {facts.most_common()[-3:]}")
size = lambda n: len(tok.encode(n["prompt"] + n["completion"], add_special_tokens=False))
print("longest question + steps in tokens:", max(map(size, everything[-3000:] + train[-40000:])))

# ---------- rules that do not really multiply ----------
common = {}
for q in train:
    common.setdefault(tuple(map(len, map(str, numbers(q)))), []).append(q["answer"])
most = {k: Counter(v).most_common(1)[0][0] for k, v in common.items()}
place = {k: [Counter(str(x)[::-1][i] for x in v if len(str(x)) > i).most_common(1)[0][0] for i in range(max(len(str(x)) for x in v))] for k, v in common.items()}
by_size = {}
for a, b in pairs:
    by_size.setdefault((len(str(a)), len(str(b))), []).append((a, b))


def near(a, b):                                                    # remembers the closest training pair
    x, y = min(by_size[len(str(a)), len(str(b))], key=lambda p: abs(p[0] - a) / a + abs(p[1] - b) / b)
    return x * y


def no_carry(a, b):                                                # does all steps but forgets every carry
    out = [0] * 6
    for i, x in enumerate(str(a)[::-1]):
        for j, y in enumerate(str(b)[::-1]):
            out[i + j] = (out[i + j] + int(x) * int(y)) % 10
    return int("".join(map(str, out[::-1])))


top = lambda n: int(str(n)[0]) * 10 ** (len(str(n)) - 1)
S = lambda a, b: (len(str(a)), len(str(b)))
RULES = {"first digits only": lambda a, b: top(a) * top(b), "most common product": lambda a, b: most[S(a, b)], "copy the longer number": lambda a, b: max(a, b),
         "most common digit per place": lambda a, b: int("".join(place[S(a, b)][::-1])), "closest training pair": near, "forgets the carries": no_carry}


def digits_right(guess, true):
    g = str(guess).zfill(len(str(true)))[-len(str(true)):]
    return sum(x == y for x, y in zip(g, str(true))) / len(str(true))


show = {n: [numbers(q) for q in d][:150] for n, d in tests.items() if n.endswith("/test") or n.endswith("numbers")}
print("\nRULES THAT DO NOT MULTIPLY: exact answers right / digits right")
for title, rule in RULES.items():
    print(title)
    for kind in ("test", "test_held_out_numbers"):
        print(f"  {kind:22s}" + "".join(f"  {n.split('/')[0]} {sum(rule(*p) == p[0] * p[1] for p in d) / len(d):.0%}/{sum(digits_right(rule(*p), p[0] * p[1]) for p in d) / len(d):.0%}" for n, d in show.items() if n.endswith("/" + kind)))
print("DONE")
