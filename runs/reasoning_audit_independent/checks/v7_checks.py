"""Independent pre-training audit of output/reasoning_v7_any_word. usage: python -I v7_checks.py <proj> <out json>"""
import json, re, sys
from collections import Counter, defaultdict

P, OUT = sys.argv[1], sys.argv[2]
Q = re.compile(r'\nQuestion: How many times does the word "([^"]+)" appear\?\n$')
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]


def parse(prompt):
    m = Q.search(prompt)
    return [l.split(". ", 1)[1] for l in prompt[: m.start()].split("\n")], m.group(1)


def cnt(w, text):
    return sum(1 for t in re.findall(r"[a-z]+", text.lower()) if t == w)


def norm(t):
    return " ".join(re.findall(r"[a-z]+", t.lower()))


v7 = {s: L(f"{P}/output/reasoning_v7_any_word/{s}.jsonl") for s in ["train", "dev", "test"]}
R = {}

# 1. recount + balance
for s, rows in v7.items():
    bad = sum(cnt(parse(e["prompt"])[1], " ".join(parse(e["prompt"])[0])) != e["answer"] for e in rows)
    R[f"1_{s}"] = {"n": len(rows), "answer_wrong_by_my_count": bad, "answers": dict(sorted(Counter(e["answer"] for e in rows).items())),
                   "different_words": len({parse(e["prompt"])[1] for e in rows})}

# 2. held-out words: never ASKED in any training file of the chain
chain = {
    "output/reasoning/train.jsonl": f"{P}/output/reasoning/train.jsonl",
    "output/reasoning/rl_train.jsonl": f"{P}/output/reasoning/rl_train.jsonl",
    "output/reasoning_fair/train.jsonl": f"{P}/output/reasoning_fair/train.jsonl",
    "output/reasoning_fair_long/train.jsonl": f"{P}/output/reasoning_fair_long/train.jsonl",
    "output/reasoning_v6_short/train.jsonl": f"{P}/output/reasoning_v6_short/train.jsonl",
    "output/reasoning_v7_any_word/train.jsonl": f"{P}/output/reasoning_v7_any_word/train.jsonl",
    "output/reasoning_v7_any_word/dev.jsonl (used to choose the model)": f"{P}/output/reasoning_v7_any_word/dev.jsonl",
}
nw = L(f"{P}/output/reasoning_fair_new_words/test.jsonl")
held = {parse(e["prompt"])[1] for e in nw}
hand = set()
for row in open(f"{P}/runs/reasoning_v6/handmade_stories.txt", encoding="utf-8"):
    if row.strip() and row[0] != "#":
        hand.add(row.split("|")[0].strip())
asked = {}
inside_story = {}
for name, path in chain.items():
    rows = L(path)
    aw = Counter()
    story_words = Counter()
    for e in rows:
        try:
            lines, w = parse(e["prompt"])
        except Exception:
            w = re.search(r'the word "([^"]+)"', e["prompt"]).group(1)
            lines = [e["prompt"]]
        aw[w] += 1
        if "v7" in name:
            story_words.update(set(re.findall(r"[a-z]+", " ".join(lines).lower())))
    asked[name] = {"held_out_new_words_asked": sorted(held & set(aw)), "handmade_words_asked": sorted(hand & set(aw)),
                   "questions_asking_them": sum(aw[w] for w in (held | hand))}
    if story_words:
        inside_story[name] = {"held_out_words_that_still_appear_inside_stories": len(held & set(story_words)),
                              "stories_containing_one": None}
R["2_held_out_words"] = {"n_new_words": len(held), "n_handmade_words": len(hand), "handmade_words": sorted(hand),
                         "per_file": asked, "inside_v7_stories": inside_story}
# also: v7 test words == train words? (so v7 test is NOT a new-word test)
trw = {parse(e["prompt"])[1] for e in v7["train"]}
tew = {parse(e["prompt"])[1] for e in v7["test"]}
R["2b_v7_test_words_also_asked_in_v7_train"] = f"{len(tew & trw)} of {len(tew)}"

# 3. overlap of test stories (new words, v7 test, handmade) with all training stories
train_lines, train_stories = set(), set()
for name, path in chain.items():
    if "dev" in name:
        continue
    for e in L(path):
        try:
            lines, _ = parse(e["prompt"])
        except Exception:
            continue
        train_stories.add(norm(" ".join(lines)))
        train_lines.update(norm(l) for l in lines)


def ov(rows):
    st = sum(norm(" ".join(parse(e["prompt"])[0])) in train_stories for e in rows)
    ln = [norm(l) in train_lines for e in rows for l in parse(e["prompt"])[0]]
    full3 = sum(sum(norm(l) in train_lines for l in parse(e["prompt"])[0]) >= 3 for e in rows)
    return {"n": len(rows), "same_story": st, "share_of_lines_seen_in_training": round(sum(ln) / len(ln), 4),
            "stories_with_3+_lines_seen": full3}


R["3_overlap"] = {"fair_new_words/test": ov(nw), "v7/test": ov(v7["test"]), "v7/dev": ov(v7["dev"])}

# 4. shortcut rules that never compare words to the asked word carefully
common = Counter()
for e in L(f"{P}/output/reasoning_fair/train.jsonl")[:40000]:
    common.update(re.findall(r"[a-z]+", " ".join(parse(e["prompt"])[0]).lower()))
COMMON = {w for w, _ in common.most_common(600)}


def rules(e):
    lines, w = parse(e["prompt"])
    text = " ".join(lines)
    toks = re.findall(r"[a-z]+", text.lower())
    rare = Counter(t for t in toks if t not in COMMON)
    present = w in toks
    rep = max(rare.values()) if rare else 0
    caps_mid = sum(1 for l in lines for m in re.finditer(r"(?<=[a-z,] )[A-Z][a-z]+", l))
    return {
        "most repeated uncommon word's count (asked word not read)": min(rep, 3),
        "present? then most-repeated uncommon word's count, else 0": (min(rep, 3) if present else 0),
        "present? then max(1, repeats of any uncommon word), else 0": (max(1, min(rep, 3)) if present else 0),
        "number of uncommon words": min(len([t for t in toks if t not in COMMON]), 3),
        "substring count (no word edges)": text.lower().count(w),
        "lines with the word (yes/no)": sum(cnt(w, l) > 0 for l in lines),
    }


def score(rows):
    s = defaultdict(int)
    for e in rows:
        for k, v in rules(e).items():
            s[k] += v == e["answer"]
    return {k: round(v / len(rows), 4) for k, v in s.items()}


# learned lookup: (present, max repeat of uncommon, number uncommon) -> majority train answer
def key(e):
    lines, w = parse(e["prompt"])
    toks = re.findall(r"[a-z]+", " ".join(lines).lower())
    rare = Counter(t for t in toks if t not in COMMON)
    return (w in toks, min(max(rare.values()) if rare else 0, 4), min(len(rare), 8), len(lines))


tab = defaultdict(Counter)
for e in v7["train"]:
    tab[key(e)][e["answer"]] += 1
learned = lambda rows: round(sum((tab.get(key(e)) or Counter({0: 1})).most_common(1)[0][0] == e["answer"] for e in rows) / len(rows), 4)
R["4_shortcuts"] = {
    "v7/test": {**score(v7["test"]), "LEARNED table (present, top repeat of uncommon word, # uncommon words, lines)": learned(v7["test"])},
    "fair_new_words/test (natural text)": {**score(nw), "LEARNED table from v7 (same features)": learned(nw)},
}
# 5. odd placement: is the asked word in v7 always a swapped-in word? (it never appears naturally, by construction)
# measure: share of asked-word copies capitalised mid-sentence or at a line start vs natural stories
def caps_rate(rows):
    tot = cap = 0
    for e in rows:
        lines, w = parse(e["prompt"])
        for l in lines:
            for m in re.finditer(rf"(?i)(?<![a-z]){w}(?![a-z])", l):
                tot += 1
                cap += l[m.start()].isupper()
    return round(cap / max(tot, 1), 4)


R["5_asked_word_written_with_a_capital"] = {"v7/train": caps_rate(v7["train"][:20000]), "fair/train (natural)": caps_rate(L(f"{P}/output/reasoning_fair/train.jsonl")[:20000]),
                                             "fair_new_words/test": caps_rate(nw)}
# 6. handmade set balance
hb = Counter()
for row in open(f"{P}/runs/reasoning_v6/handmade_stories.txt", encoding="utf-8"):
    if row.strip() and row[0] != "#":
        parts = [x.strip() for x in row.split("|")]
        w, lines = parts[0], parts[1:]
        hb[sum(cnt(w.lower(), l) for l in lines)] += 1
R["6_handmade_answers"] = dict(sorted(hb.items()))
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps(R, indent=1))
