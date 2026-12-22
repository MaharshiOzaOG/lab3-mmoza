#!/usr/bin/env python3
r"""MoE data v2: the mixes, built only from the finished task sets. Data only.

  output\moe_task_mix_v1    prompts with 2 or 3 tasks, each in its own numbered block:
                            [1] story ... Question: Where is the ball?
                            [2] story ... Question: How many times does the word "red" appear?
                            <think> [1] line 1: ball box. ... [2] line 1 has 0, total 0. ... </think> Answer: [1] bag [2] 3
                            One pair (where + word math) and one triple (count + who + word math) are NEVER in training.
  output\moe_sft_mix_v1     the fine-tuning set: count 20%, where/who/word math 25%, multiply up to 2x2 35%,
                            mixes 10%, plain stories 10% (MoE plan)
  output\moe_base_mix_v1    the base text: 90% stories + 10% task text, about 60M tokens (packed afterwards)

v2: any story or training question with a dev or test name or word of the 3 new tasks in it is left out,
and every row is at most 500 tokens (v1 had both problems in a few rows).

Training parts only use training questions. Dev and test questions, names and words stay out of all three.

usage (CPU, a few minutes):  .venv\Scripts\python.exe scripts\make_moe_mixes.py
"""
import json
import re
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

TOKENIZER = "assets/tokenizers/english_bytebpe_8k.json"
STORIES = "output/english_data/tinystories_train_300k.jsonl"
MIX, SFT, BASE = Path("output/moe_task_mix_v2"), Path("output/moe_sft_mix_v2"), Path("output/moe_base_mix_v2")
KEPT_OUT = [{"where", "wordmath"}, {"count", "who", "wordmath"}]   # never in training: not even inside a bigger mix
SMALL = ["1x1", "2x1", "1x2", "2x2"]
rng = random.Random(7)
tok = None


def held_out_words():
    out = set()
    for t in ("where", "who", "wordmath"):
        for kind in json.load(open(f"output/task_{t}_v1/words.json")).values():
            out |= {w.lower() for split in ("dev", "test") for w in kind[split]}
    return out


HELD = held_out_words()
clean = lambda text: not set(re.findall(r"[a-z]+", text.lower())) & HELD


def load(path, task=None, **more):
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    return [{**r, "task": task or r["task"], **more} for r in rows]


def n_tokens(text):
    return len(tok.encode(text, add_special_tokens=False))


def lines_in(q):
    return q["prompt"].count("\n") - 1


# ---------- the parts: training, dev and test questions of every task ----------
def parts():
    p = {"train": {}, "dev": {}, "test": {}}
    p["train"]["count"] = [q for q in load("output/reasoning_v8b/train.jsonl", "count") if clean(q["prompt"])]
    p["dev"]["count"] = load("output/reasoning_v8b/dev.jsonl", "count")
    p["test"]["count"] = load("output/reasoning_v8b/test_new_words.jsonl", "count")
    for t in ("where", "who", "wordmath"):
        for split in p:
            p[split][t] = load(f"output/task_{t}_v1/{split}.jsonl")
    for split, name in (("train", "train"), ("dev", "dev"), ("test", "test")):
        p[split]["multiply"] = [q for s in SMALL if Path(f"output/multiply_v1/{s}/{name}.jsonl").exists()
                                for q in load(f"output/multiply_v1/{s}/{name}.jsonl", "multiply", size=s)]
    return p


def block(q, k):
    """One question as block k: its prompt, its steps and its answer."""
    steps, answer = q["completion"][len("<think> "):].split(" </think> Answer: ")
    return f"[{k}] {q['prompt']}", f"[{k}] {steps}", f"[{k}] {answer}"


def mixed(questions):
    b = [block(q, k) for k, q in enumerate(questions, 1)]
    return {"prompt": "".join(x[0] for x in b), "completion": "<think> " + " ".join(x[1] for x in b) + " </think> Answer: " + " ".join(x[2] for x in b),
            "answers": [q["answer"] for q in questions], "tasks": [q["task"] for q in questions], "task": "mix"}


def make_mixes(pool, n, allowed):
    """n prompts with 2 or 3 tasks; allowed(tasks) says which task mixes may be used."""
    out, seen = [], set()
    while len(out) < n:
        k = rng.choice([2, 2, 3])
        tasks = [rng.choice(list(pool)) for _ in range(k)]                    # the same task twice is fine
        if not allowed(tasks):
            continue
        qs = []
        for t in tasks:
            q = rng.choice(pool[t])
            if t == "count" and lines_in(q) > (4 if k == 3 else 5):          # plan v3: short stories in a mix
                continue
            qs.append(q)
        if len(qs) < k:
            continue
        m = mixed(qs)
        if m["prompt"] in seen or n_tokens(m["prompt"] + m["completion"]) + 2 > 500:
            continue
        seen.add(m["prompt"])
        out.append({**m, "_questions": qs})                            # kept only while building, never written
    return out


kept_out = lambda tasks: any(s <= set(tasks) for s in KEPT_OUT[:1]) or set(tasks) == KEPT_OUT[1] and len(tasks) == 3


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}) + "\n" for r in rows)
    print(f"{str(path):48s} {len(rows):8d} rows", flush=True)


def story_length(line):
    text = json.loads(line)["text"]
    return len(tok.encode(text, add_special_tokens=False)) + 2, text


def init():
    global tok
    tok = load_tokenizer(TOKENIZER)


if __name__ == "__main__":
    init()
    for folder in (MIX, SFT, BASE):
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder} is not empty. Old data is kept.")
    p = parts()

    # ---------- 1. the task mixes ----------
    mixes = {"train": make_mixes(p["train"], 30000, lambda t: not kept_out(t)),
             "dev": make_mixes(p["dev"], 500, lambda t: not kept_out(t)),
             "test_mix_seen": make_mixes(p["test"], 1000, lambda t: not kept_out(t)),
             "test_mix_new_pair": make_mixes(p["test"], 500, lambda t: sorted(t) == ["where", "wordmath"]),
             "test_mix_new_triple": make_mixes(p["test"], 500, lambda t: sorted(t) == ["count", "who", "wordmath"])}
    swapped = [{**mixed(m["_questions"][::-1]), "before": m["answers"]} for m in mixes["test_mix_seen"][:500]]   # same blocks, other order
    mixes["test_mix_swapped"] = swapped
    for name, rows in mixes.items():
        write(MIX / f"{name}.jsonl", rows)

    # ---------- 2. stories: base gets the first ones, fine-tuning the last ones ----------
    with open(STORIES, encoding="utf-8") as f, Pool(12, initializer=init) as pool:   # each worker loads the tokenizer once
        stories = [(n, t) for n, t in pool.map(story_length, f, chunksize=2000) if n <= 500 and t.isascii() and clean(t)]
    print(f"{len(stories)} stories of at most 512 tokens", flush=True)
    sft_stories = stories[-15000:]
    stories = stories[:-15000]

    # ---------- 3. the fine-tuning set ----------
    share = {"count": 30000, "where": 12500, "who": 12500, "wordmath": 12500}
    train = [q for t, n in share.items() for q in rng.sample(p["train"][t], n)]
    weights = {"1x1": 0.05, "2x1": 0.15, "1x2": 0.15, "2x2": 0.65}       # multiply: 52,500 rows from 2,881 pairs
    by_size = {s: [q for q in p["train"]["multiply"] if q["size"] == s] for s in SMALL}
    train += [rng.choice(by_size[rng.choices(SMALL, [weights[s] for s in SMALL])[0]]) for _ in range(52500)]
    train += [{k: v for k, v in m.items() if k != "_questions"} for m in rng.sample(mixes["train"], 15000)]
    train += [{"prompt": "", "completion": t, "task": "story"} for _, t in sft_stories]
    rng.shuffle(train)
    write(SFT / "train.jsonl", train)
    dev = [q for t in ("count", "where", "who", "wordmath") for q in p["dev"][t][:300]] + p["dev"]["multiply"] + [{k: v for k, v in m.items() if k != "_questions"} for m in mixes["dev"][:300]]
    write(SFT / "dev.jsonl", dev)

    # ---------- 4. the base text: stories until 54M tokens, then 6M tokens of task text ----------
    base, total = [], 0
    for n, t in stories:
        if total >= 54_000_000:
            break
        base.append({"text": t, "task": "story"})
        total += n
    print(f"base: {len(base)} stories, {total:,} tokens", flush=True)
    task_share = {"count": 0.22, "where": 0.093, "who": 0.093, "wordmath": 0.094, "multiply": 0.39, "mix": 0.11}
    pools = {**p["train"], "mix": mixes["train"]}
    pools["mix"] = [{k: v for k, v in m.items() if k != "_questions"} for m in pools["mix"]]
    task_tokens = 0
    for t, s in task_share.items():
        goal, got = 6_000_000 * s, 0
        while got < goal:
            q = rng.choice(pools[t])
            n = n_tokens(q["prompt"] + q["completion"]) + 2
            base.append({"text": q["prompt"] + q["completion"], "task": t})
            got += n
        task_tokens += got
        print(f"   {t:9s} {got:>11,} tokens", flush=True)
    rng.shuffle(base)
    print(f"base: {total + task_tokens:,} tokens, task text {task_tokens / (total + task_tokens):.1%}", flush=True)
    write(BASE / "base_text.jsonl", base)
    print("DONE")
