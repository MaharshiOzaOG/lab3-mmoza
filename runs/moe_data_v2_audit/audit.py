r"""Independent audit of MoE data v2. Read-only: changes no data. Written from scratch, not from the builder's checker.

1. Lengths: every row tokenized again (+2 special tokens), and the packed base file re-read.
2. Leaks: held-out names/words (all 4 tasks), dev/test questions or stories inside training (whole or as a mix block),
   multiply pairs (either order) and held-out numbers, kept-out mixes (task types found from the text itself).
3. Overlaps: dev vs test, fine-tuning stories vs base stories, test mixes vs training mixes.
4. Guessing: answer balance per task and per block position; dumb guesses on train, dev and test.
5. Swapped test = seen test blocks in the other order; new pair / new triple never in training.
6. Break tests: my own checks must fire on planted bad rows and on v1 (known 37 word hits).
usage:  .venv\Scripts\python.exe -u runs\moe_data_v2_audit\audit.py
"""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from glob import glob
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
O = "output/"
OUT = "runs/moe_data_v2_audit/"
TOK = "assets/tokenizers/english_bytebpe_8k.json"
MAXLEN = 512
WORD = re.compile(r"[a-z]+")
BLOCK = re.compile(r"\[(\d)\] ")
tok = None
results, fails, warns = {}, [], []


def init():
    global tok
    from src.tokenizer.loading import load_tokenizer
    tok = load_tokenizer(TOK)


def ntok(text):
    return len(tok.encode(text, add_special_tokens=False)) + 2


def rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def text_of(r):
    return r["text"] if "text" in r else r["prompt"] + r["completion"]


def prompt_of(r):
    if "prompt" in r:
        return r["prompt"]
    t = r["text"]
    return t.split("<think>")[0] if "<think>" in t else None


def blocks(p):
    if not p.startswith("[1] "):
        return [p]
    parts = BLOCK.split(p)[1:]
    return [parts[i + 1] for i in range(0, len(parts), 2)]


def kind(b):
    """Task type read from the question text itself (not from the 'tasks' field)."""
    if re.match(r"Question: \d+ x \d+ = \?\n$", b):
        return "multiply"
    q = b.strip().split("\n")[-1]
    if q.startswith("Question: Where"):
        return "where"
    if q.startswith("Question: Who"):
        return "who"
    if re.search(r'the word "[^"]+"', q):
        return "count"
    if q.startswith("Question: How many"):
        return "wordmath"
    return "?"


def story(b):
    return "\n".join(x for x in b.split("\n") if not x.startswith("Question:"))


def say(*a):
    print(*a, flush=True)


def check(name, bad, show=(), warn=False):
    say(f"  {'PASS' if bad == 0 else ('WARN' if warn else 'FAIL')}  {name}: {bad}")
    for s in list(show)[:2]:
        say(f"        e.g. {str(s)[:160]!r}")
    results[name] = bad
    if bad:
        (warns if warn else fails).append(name)


if __name__ == "__main__":
    t0 = time.time()
    init()
    V2 = {"sft train": O + "moe_sft_mix_v2/train.jsonl", "sft dev": O + "moe_sft_mix_v2/dev.jsonl",
          "mix train": O + "moe_task_mix_v2/train.jsonl", "mix dev": O + "moe_task_mix_v2/dev.jsonl",
          **{f"mix {f.split('test_mix_')[1][:-6]}": f.replace("\\", "/") for f in glob(O + "moe_task_mix_v2/test_mix_*.jsonl")},
          "base": O + "moe_base_mix_v2/base_text.jsonl"}
    D = {k: rows(v) for k, v in V2.items()}
    TRAIN = ["sft train", "mix train", "base"]
    say(f"loaded {', '.join(f'{k} {len(v):,}' for k, v in D.items())}  ({time.time() - t0:.0f}s)\n")

    # ============ 1. lengths ============
    say("== 1. lengths (my own tokenizing, +2 special tokens)")
    with Pool(12, initializer=init) as pool:
        for k, rs in D.items():
            n = np.array(pool.map(ntok, [text_of(r) for r in rs], chunksize=500))
            say(f"  {k:22s} rows {len(n):>8,}  mean {n.mean():6.1f}  max {n.max():4d}  >500: {(n > 500).sum()}  >512: {(n > MAXLEN).sum()}")
            results[f"len {k}"] = {"mean": float(n.mean()), "max": int(n.max()), "over512": int((n > MAXLEN).sum())}
            check(f"{k}: rows over {MAXLEN} tokens", int((n > MAXLEN).sum()))
        # break test: a planted long row must be caught
        long_row = text_of(D["mix train"][0]) * 3
        check("break test: planted long row NOT caught", int(pool.apply(ntok, (long_row,)) <= MAXLEN))
    P = O + "packed/moe_base_mix_v2/"
    meta = json.load(open(P + "metadata.json"))
    L = np.load(P + "lengths.npy")
    offs = np.load(P + "offsets.npy")
    nbin = __import__("os").path.getsize(P + "tokens.bin") // 2
    idx = {s: np.load(P + f"{s}_idx.npy") for s in ("train", "val", "test")}
    say(f"  packed: {len(L):,} rows, max {L.max()}, sum {L.sum():,}, tokens.bin {nbin:,}, meta {meta['total_tokens']:,}, "
        f"split {[len(v) for v in idx.values()]}")
    check("packed: rows over 512 / count or token mismatch",
          int((L > MAXLEN).sum()) + int(len(L) != len(D["base"])) + int(L.sum() != nbin) + int(nbin != meta["total_tokens"]))
    overlap = len(set(idx["train"]) & set(idx["val"])) + len(set(idx["train"]) & set(idx["test"]))
    check("packed: train/val index overlap", overlap)

    # ============ 2. leaks ============
    say("\n== 2. leaks")
    held = set()
    for t in ("where", "who", "wordmath"):
        for kd in json.load(open(f"{O}task_{t}_v1/words.json")).values():
            held |= {w.lower() for s in ("dev", "test") for w in kd[s]}
    kw = json.load(open(O + "reasoning_v8b/kept_out_words.json"))
    count_held = {w.lower() for k in ("test_words", "dev_words", "test_made_up") for w in kw[k]}
    say(f"  held-out names/words: {len(held)}; counting dev/test words: {len(count_held)}")

    srcs = glob(O + "task_*_v1/dev.jsonl") + glob(O + "task_*_v1/test*.jsonl") + [O + "reasoning_v8b/dev.jsonl"] \
        + glob(O + "reasoning_v8b/test*.jsonl") + glob(O + "multiply_v1/*/dev.jsonl") + glob(O + "multiply_v1/*/test*.jsonl")
    heldq, heldstory, pairs = set(), set(), set()
    src_rows = {}
    for f in srcs:
        for r in rows(f):
            heldq.add(r["prompt"])
            src_rows[r["prompt"]] = r
            if kind(r["prompt"]) != "multiply":
                heldstory.add(story(r["prompt"]))
            m = re.match(r"Question: (\d+) x (\d+)", r["prompt"])
            if m:
                pairs.add((int(m[1]), int(m[2])))
    for k in D:
        if k not in TRAIN:
            for r in D[k]:
                for b in blocks(r["prompt"]):
                    heldq.add(b)
                    if kind(b) != "multiply":
                        heldstory.add(story(b))
    train_rows_by_prompt = {}
    for f in glob(O + "task_*_v1/train.jsonl") + [O + "reasoning_v8b/train.jsonl"] + glob(O + "multiply_v1/*/train.jsonl"):
        for r in rows(f):
            train_rows_by_prompt[r["prompt"]] = r
    say(f"  dev/test source files {len(srcs)}, dev/test questions {len(heldq):,}, stories {len(heldstory):,}")

    for k in TRAIN:
        say(f"  -- {k}")
        wh, cw_q, cw_story, ex, st, mp, mh, ko, unk = [], [], 0, [], [], [], [], [], []
        for r in D[k]:
            text = text_of(r)
            words = set(WORD.findall(text.lower()))
            if words & held:
                wh.append(text)
            p = prompt_of(r)
            if p is None:
                if words & count_held:
                    cw_story += 1
                continue
            bs = blocks(p)
            for b in bs:
                if b in heldq:
                    ex.append(b)
                elif kind(b) != "multiply" and story(b) in heldstory:
                    st.append(b)
                m = re.search(r'the word "([^"]+)"', b)
                if m and m[1].lower() in count_held:
                    cw_q.append(b)
                m = re.match(r"Question: (\d+) x (\d+)", b)
                if m:
                    a, c = int(m[1]), int(m[2])
                    if (a, c) in pairs or (c, a) in pairs:
                        mp.append(b)
                    if any(70 <= x <= 79 or 900 <= x <= 999 or "55" in str(x) for x in (a, c)):
                        mh.append(b)
            ks = [kind(b) for b in bs]
            if "?" in ks:
                unk.append(p)
            if len(bs) > 1 and ({"where", "wordmath"} <= set(ks) or sorted(ks) == ["count", "who", "wordmath"]):
                ko.append(ks)
        check(f"{k}: rows with held-out name/word", len(wh), wh)
        check(f"{k}: dev/test questions (whole or as mix block)", len(ex), ex)
        check(f"{k}: dev/test STORY reused with another question", len(st), st)
        check(f"{k}: counting questions asking a dev/test word", len(cw_q), cw_q)
        check(f"{k}: multiply dev/test pairs (either order)", len(mp), mp)
        check(f"{k}: multiply held-out numbers", len(mh), mh)
        check(f"{k}: kept-out mixes (types read from text)", len(ko), ko)
        check(f"{k}: blocks whose task type I could not read", len(unk), unk)
        say(f"  info  {k}: plain stories containing a counting dev/test word (normal English, not a question): {cw_story}")
        results[f"{k}: stories with counting dev/test word"] = cw_story

    # ============ 3. overlaps ============
    say("\n== 3. overlaps")
    devq = {b for k in ("sft dev", "mix dev") for r in D[k] for b in blocks(r["prompt"])}
    testq = {b for k in D if k.startswith("mix ") and k not in ("mix train", "mix dev") for r in D[k] for b in blocks(r["prompt"])}
    check("dev blocks also in test blocks", len(devq & testq))
    sft_st = {r["completion"] for r in D["sft train"] if r.get("task") == "story"}
    base_st = {r["text"] for r in D["base"] if r.get("task") == "story"}
    check("fine-tuning stories also in base text (info)", len(sft_st & base_st), warn=True)
    trainmix = {r["prompt"] for r in D["mix train"]}
    check("test/dev mix prompts found in training mixes", sum(r["prompt"] in trainmix for k in D if k.startswith("mix ") and k != "mix train" for r in D[k]))
    dup = Counter(r["prompt"] for r in D["mix train"])
    check("duplicate prompts inside mix train", sum(v - 1 for v in dup.values()), warn=True)

    # ============ 4. swapped / new pair / new triple ============
    say("\n== 4. held-out mixes")
    seen, sw = D["mix seen"], D["mix swapped"]
    bad = sum(not (blocks(a["prompt"]) == blocks(b["prompt"])[::-1] and a["answers"] == b["answers"][::-1]) for a, b in zip(sw, seen))
    check("swapped rows that are not seen rows reversed", bad + abs(len(sw) - 500))
    same_order = sum(blocks(a["prompt"]) == blocks(a["prompt"])[::-1] for a in sw)
    check("swapped rows identical to original (palindrome order, useless)", same_order, warn=True)
    for k, want in (("mix new_pair", ["where", "wordmath"]), ("mix new_triple", ["count", "who", "wordmath"])):
        bad = sum(sorted(kind(b) for b in blocks(r["prompt"])) != want for r in D[k])
        check(f"{k}: rows not exactly {want}", bad)
    train_sets = Counter(tuple(sorted(set(kind(b) for b in blocks(p)))) for k in TRAIN for r in D[k]
                         if (p := prompt_of(r)) and p.startswith("[1] "))
    say(f"  info  training mix task sets: {len(train_sets)} kinds; most common {train_sets.most_common(3)}")
    results["train mix task sets"] = {"+".join(k): v for k, v in train_sets.items()}

    # ============ 5. guessing ============
    say("\n== 5. guessing (dumb guesses; high score on test = shortcut)")
    def per_task_rows(rs):
        out = defaultdict(list)
        for r in rs:
            p = r["prompt"]
            bs = blocks(p)
            ans = r.get("answers") or [r.get("answer")]
            if len(bs) == 1 and "answers" not in r:
                ans = [r.get("answer")]
            for b, a in zip(bs, ans):
                src = src_rows.get(b) or train_rows_by_prompt.get(b) or {}
                out[kind(b)].append((b, a, src.get("rules", {})))
        return out
    trainT = per_task_rows(D["sft train"] + D["mix train"])
    guess = {}
    for split in ("mix dev", "mix seen", "mix new_pair", "mix new_triple", "sft dev"):
        T = per_task_rows(D[split])
        for t, items in sorted(T.items()):
            if t == "?":
                continue
            top = Counter(str(a) for _, a, _ in trainT[t]).most_common(1)[0][0]
            g = {"most common train answer": np.mean([str(a) == top for _, a, _ in items])}
            for rule in items[0][2]:
                g[rule] = np.mean([str(rl.get(rule)) == str(a) for _, a, rl in items])
            if t == "count":
                g["answer 0"] = np.mean([str(a) == "0" for _, a, _ in items])
                g["lines that have the word"] = np.mean([str(sum(bool(re.search(r"\b" + re.escape(m[1]) + r"\b", ln, re.I))
                                                                   for ln in story(b).split("\n"))) == str(a)
                                                         for b, a, _ in items if (m := re.search(r'the word "([^"]+)"', b))])
            if t == "multiply":
                g["first number x last digit only"] = np.mean([int(re.findall(r"\d+", b)[0]) * (int(re.findall(r"\d+", b)[1]) % 10) == a for b, a, _ in items])
            best = max(g, key=g.get)
            guess[f"{split} {t}"] = {k: round(float(v), 3) for k, v in g.items()}
            flag = g[best] >= 0.5 and t != "count" or g[best] >= 0.8
            say(f"  {'WARN' if flag else 'ok  '}  {split:15s} {t:9s} n={len(items):5d}  best dumb guess: {best} = {g[best]:.0%}")
            if flag:
                warns.append(f"dumb guess {split} {t} {best} {g[best]:.0%}")
    results["dumb guesses"] = guess

    say("\n  answer balance per task (train, top answers share)")
    for t, items in sorted(trainT.items()):
        c = Counter(str(a) for _, a, _ in items)
        say(f"    {t:9s} n={len(items):6d}  distinct {len(c):5d}  top: {[(a, f'{n / len(items):.0%}') for a, n in c.most_common(4)]}")
    say("\n  task per block position (mix train)")
    pos = defaultdict(Counter)
    for r in D["mix train"]:
        for i, b in enumerate(blocks(r["prompt"]), 1):
            pos[i][kind(b)] += 1
    for i in sorted(pos):
        tot = sum(pos[i].values())
        say(f"    block {i}: " + ", ".join(f"{t} {n / tot:.0%}" for t, n in sorted(pos[i].items())))
    results["task per position"] = {i: dict(c) for i, c in pos.items()}
    nblk = Counter(len(blocks(r["prompt"])) for r in D["mix train"])
    say(f"    blocks per prompt: {dict(nblk)}")

    # ============ 6. break test on v1 ============
    say("\n== 6. break test: my word check on v1 (must find hits, builder said 37)")
    v1 = 0
    for f in (O + "moe_sft_mix_v1/train.jsonl", O + "moe_task_mix_v1/train.jsonl", O + "moe_base_mix_v1/base_text.jsonl"):
        n = sum(bool(set(WORD.findall(text_of(json.loads(x)).lower())) & held) for x in open(f, encoding="utf-8"))
        say(f"    {f}: {n}")
        v1 += n
    results["v1 word hits"] = v1
    check("break test: v1 word hits NOT found", int(v1 == 0))

    say(f"\nFAILS: {fails if fails else 'none'}")
    say(f"WARNS: {warns if warns else 'none'}")
    say("RESULT:", "ALL PASS" if not fails else "FAIL")
    json.dump({"results": results, "fails": fails, "warns": warns}, open(OUT + "results.json", "w"), indent=1, default=str)
    say(f"DONE ({time.time() - t0:.0f}s)")
