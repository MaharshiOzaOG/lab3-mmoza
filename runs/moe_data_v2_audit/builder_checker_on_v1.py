r"""Leak and held-out check of the MoE v2 data. Read-only: changes no data.

1. No dev/test name or word of where / who / word math in any training text.
2. No dev or test question word-for-word in training (also not as one block of a mix, multiply also in swapped order).
3. The kept-out mixes (where + word math; count + who + word math) never in training.
4. Counting: no training question asks about a dev/test word. Multiply: no held-out number in training.
5. Info: how many test rows use held-out words; swapped test really is the same blocks in other order.
usage:  .venv\Scripts\python.exe -u runs\moe_data_v1_check\check_leaks.py
"""
import json
import re
from collections import Counter
from glob import glob

O = "output/"
SPLIT = re.compile(r"\[\d\] ")


def rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def prompt_of(r):
    if "prompt" in r:
        return r["prompt"]
    return r["text"].split("<think>")[0] if "<think>" in r["text"] else None    # base text: task rows have <think>


def blocks(p):
    return [b for b in SPLIT.split(p) if b] if p.startswith("[1] ") else [p]


def mult_pair(p):
    m = re.match(r"Question: (\d+) x (\d+) = \?\n$", p)
    return (int(m[1]), int(m[2])) if m else None


fails = []


def report(name, n, show=()):
    ok = n == 0
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {n}", flush=True)
    for s in list(show)[:3]:
        print(f"        e.g. {s[:150]!r}")
    if not ok:
        fails.append(name)


# ---------- held-out names / words ----------
held = set()
for t in ("where", "who", "wordmath"):
    for kind in json.load(open(f"{O}task_{t}_v1/words.json")).values():
        held |= {w.lower() for s in ("dev", "test") for w in kind[s]}
kw = json.load(open(f"{O}reasoning_v8b/kept_out_words.json"))
count_held = {w.lower() for k in ("test_words", "dev_words", "test_made_up") for w in kw[k]}
print(f"held-out names/words (where/who/wordmath): {len(held)};  counting dev/test words: {len(count_held)}")

# ---------- training data ----------
train = {"sft train": rows(O + "moe_sft_mix_v1/train.jsonl"),
         "task mix train": rows(O + "moe_task_mix_v1/train.jsonl"),
         "base text": rows(O + "moe_base_mix_v1/base_text.jsonl")}
mix_tasks = {r["prompt"]: r["tasks"] for r in train["task mix train"]}

# ---------- dev / test data ----------
held_files = glob(O + "task_*_v1/dev.jsonl") + glob(O + "task_*_v1/test*.jsonl") \
    + [O + "reasoning_v8b/dev.jsonl"] + glob(O + "reasoning_v8b/test*.jsonl") \
    + glob(O + "multiply_v1/*/dev.jsonl") + glob(O + "multiply_v1/*/test*.jsonl") \
    + [O + "moe_task_mix_v1/dev.jsonl"] + glob(O + "moe_task_mix_v1/test*.jsonl") + [O + "moe_sft_mix_v1/dev.jsonl"]
test_prompts, test_pairs = set(), set()
for f in held_files:
    for r in rows(f):
        for b in blocks(r["prompt"]):
            test_prompts.add(b)
            if mult_pair(b):
                test_pairs.add(mult_pair(b))
print(f"dev/test files: {len(held_files)}, dev/test questions: {len(test_prompts):,}\n")

for name, data in train.items():
    print(f"== {name} ({len(data):,} rows)")
    word_hits, exact, kept, count_bad, mult_bad, mult_held = [], [], [], [], [], []
    for r in data:
        text = r.get("text") or r["prompt"] + r["completion"]
        if set(re.findall(r"[a-z]+", text.lower())) & held:
            word_hits.append(text)
        p = prompt_of(r)
        if p is None:
            continue
        for b in blocks(p):
            if b in test_prompts:
                exact.append(b)
            m = re.search(r'the word "([^"]+)" appear', b)
            if m and m[1].lower() in count_held:
                count_bad.append(b)
            pr = mult_pair(b)
            if pr:
                if pr in test_pairs or pr[::-1] in test_pairs:
                    mult_bad.append(b)
                if any(70 <= x <= 79 or 900 <= x <= 999 or "55" in str(x) for x in pr):
                    mult_held.append(b)
        if p.startswith("[1] "):
            tasks = r.get("tasks") or mix_tasks.get(p)
            if tasks is None:
                kept.append("mix not found in task mix train: " + p)
            elif {"where", "wordmath"} <= set(tasks) or sorted(tasks) == ["count", "who", "wordmath"]:
                kept.append(str(tasks) + " " + p)
    report("rows with a held-out name/word", len(word_hits), word_hits)
    report("dev/test questions found word-for-word (or as a mix block)", len(exact), exact)
    report("kept-out task mixes", len(kept), kept)
    report("counting questions asking a dev/test word", len(count_bad), count_bad)
    report("multiply dev/test pairs (either order)", len(mult_bad), mult_bad)
    report("multiply with held-out numbers (70-79, 900-999, 55)", len(mult_held), mult_held)
    print()

# ---------- info on the test sets ----------
print("== test sets (info)")
for f in sorted(glob(O + "moe_task_mix_v1/test*.jsonl")):
    rs = rows(f)
    n = sum(bool(set(re.findall(r"[a-z]+", r["prompt"].lower())) & held) for r in rs)
    print(f"  {f.split('/')[-1]:28s} {len(rs):5d} rows, {n:5d} use a held-out name/word, tasks: "
          f"{dict(Counter('+'.join(sorted(r['tasks'])) for r in rs).most_common(4))}")
sw, seen = rows(O + "moe_task_mix_v1/test_mix_swapped.jsonl"), rows(O + "moe_task_mix_v1/test_mix_seen.jsonl")
same = sum(sorted(blocks(a["prompt"])) == sorted(blocks(b["prompt"])) and a["before"] == b["answers"]
           and a["answers"] == b["answers"][::-1] for a, b in zip(sw, seen))
report("swapped test rows that are NOT seen rows reversed", len(sw) - same)

print("\nRESULT:", "ALL PASS" if not fails else "FAIL: " + "; ".join(sorted(set(fails))))
print("DONE")
