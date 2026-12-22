"""Independent pre-training audit of output/reasoning_v8. usage: python v8_checks.py <out json>"""
import json, re, sys, glob, os
from collections import Counter, defaultdict
sys.path.insert(0, "/home/user/audit/checks")
from common import TOK  # tokenizer only

P = "/home/user/audit/proj"
OUT = sys.argv[1]
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
QW = re.compile(r'"([^"]+)"')


def parse(prompt):
    lines, q = [], None
    for l in prompt.rstrip("\n").split("\n"):
        m = re.match(r"(\d+)\. (.*)", l)
        if m and q is None:
            assert int(m.group(1)) == len(lines) + 1
            lines.append(m.group(2))
        else:
            q = l
    return lines, QW.findall(q)[-1], q


def cnt(w, s):
    return sum(1 for t in re.findall(r"[a-z]+", s.lower()) if t == w)


def norm(t):
    return re.findall(r"[a-z]+", t.lower())


files = {os.path.basename(f)[:-6]: L(f) for f in sorted(glob.glob(f"{P}/output/reasoning_v8/*.jsonl"))}
kept = json.load(open(f"{P}/output/reasoning_v8/kept_out_words.json"))
R = {}

# 1 recount, steps, sizes, balance
rec = {}
for name, rows in files.items():
    bad = badsteps = 0
    toks = []
    by_lines = defaultdict(Counter)
    wordings = Counter()
    for e in rows:
        lines, w, q = parse(e["prompt"])
        per = [cnt(w, l) for l in lines]
        bad += sum(per) != e["answer"]
        tot, st = 0, []
        for i, c in enumerate(per):
            tot += c
            st.append(f"line {i + 1} has {c}, total {tot}.")
        badsteps += e["completion"] != "<think> " + " ".join(st) + f" </think> Answer: {tot}"
        toks.append(1 + len(TOK.encode(e["prompt"] + e["completion"], add_special_tokens=False)) + 1)
        by_lines[len(lines)][e["answer"]] += 1
        wordings[q.replace(w, "X")] += 1
    rec[name] = {"n": len(rows), "answer_wrong": bad, "steps_wrong": badsteps, "tokens_avg": sum(toks) // len(toks),
                 "tokens_max_with_BOS_EOS": max(toks), "over_512": sum(t > 512 for t in toks),
                 "answers": dict(sorted(Counter(e["answer"] for e in rows).items())),
                 "answers_by_lines": {k: dict(sorted(v.items())) for k, v in sorted(by_lines.items())},
                 "wordings": dict(wordings.most_common(10))}
    print(name, {k: v for k, v in rec[name].items() if k not in ("answers_by_lines", "wordings")}, flush=True)
R["1_recount_sizes"] = rec

# 2 held-out words vs EVERY training file the start checkpoint (and this run) saw
chain = {"reasoning/train": f"{P}/output/reasoning/train.jsonl", "reasoning/rl_train": f"{P}/output/reasoning/rl_train.jsonl",
         "reasoning_fair/train": f"{P}/output/reasoning_fair/train.jsonl", "reasoning_v6_short/train": f"{P}/output/reasoning_v6_short/train.jsonl",
         "reasoning_fair_long/train": f"{P}/output/reasoning_fair_long/train.jsonl", "reasoning_v7_any_word/train (not in chain)": f"{P}/output/reasoning_v7_any_word/train.jsonl",
         "reasoning_v8/train": f"{P}/output/reasoning_v8/train.jsonl"}
test_names = [n for n in files if n.startswith("test")] + ["dev"]
asked_test = {n: Counter(parse(e["prompt"])[1] for e in files[n]) for n in test_names}
ho = {}
for cname, path in chain.items():
    asked, inside = set(), Counter()
    for e in L(path):
        p = e["prompt"]
        w = QW.findall(p.split("\n")[-2] if p.endswith("\n") else p)[-1]
        asked.add(w)
        inside.update(set(norm(p.rsplit("\n", 2)[0])))
    ho[cname] = {n: {"asked_in_that_file": len(set(asked_test[n]) & asked),
                     "inside_its_stories": len([w for w in asked_test[n] if inside[w] > 0]),
                     "of": len(asked_test[n])} for n in test_names}
    print(cname, ho[cname], flush=True)
R["2_held_out_vs_chain"] = ho

# 3 overlap: test/dev stories vs v8 train, ignoring renamed words (compare 5-word shingles of the text)
def sh(lines):
    t = norm(" ".join(lines))
    return {" ".join(t[i:i + 5]) for i in range(max(1, len(t) - 4))}

tr = files["train"]
inv = defaultdict(set)
trs = []
seen = {}
for e in tr:
    lines = parse(e["prompt"])[0]
    key = " ".join(lines)
    if key in seen:
        continue
    seen[key] = len(trs)
    s = sh(lines)
    trs.append(s)
    for x in s:
        inv[x].add(len(trs) - 1)
ov = {}
for n in test_names:
    hi = mid = 0
    ex = []
    done = set()
    for e in files[n]:
        lines = parse(e["prompt"])[0]
        k = " ".join(lines)
        if k in done:
            continue
        done.add(k)
        s = sh(lines)
        c = Counter()
        for x in s:
            if len(inv[x]) < 500:
                for j in inv[x]:
                    c[j] += 1
        best = max((v / len(s | trs[j]) for j, v in c.most_common(10)), default=0)
        hi += best >= 0.5
        mid += best >= 0.3
        if best >= 0.5 and len(ex) < 2:
            ex.append(lines)
    ov[n] = {"stories": len(done), "shared_5word_runs_jaccard>=0.5": hi, ">=0.3": mid, "examples": ex}
    print(n, ov[n]["stories"], hi, mid, flush=True)
R["3_near_duplicate_vs_train"] = ov

# 4 dumb rules: learned lookup tables on train, scored on each test (no word comparison beyond what's named)
def feats(e):
    lines, w, q = parse(e["prompt"])
    toks_ = norm(" ".join(lines))
    c = Counter(toks_)
    present = w in c
    lines_with = sum(cnt(w, l) > 0 for l in lines)
    return {
        "word there at all + number of lines": (present, len(lines)),
        "lines with the word (yes/no rule, no learning)": None,
        "lines with the word + number of lines (learned)": (lines_with, len(lines)),
        "word there + its first line's count only": (present, next((cnt(w, l) for l in lines if cnt(w, l)), 0)),
        "word there + how many words appear exactly 1/2/3/4/5 times": (present, tuple(min(sum(1 for v in c.values() if v == k), 9) for k in range(1, 6))),
        "word is made-up-looking + there": (present, not any(ch in "aeiouy" for ch in w[-1:]), len(w)),
        "word there + capitalised somewhere": (present, any(re.search(rf"\b{w.capitalize()}\b|\b{w.upper()}\b", l) for l in lines)),
        "letters match anywhere (no word edges, rule)": None,
    }

tab = defaultdict(lambda: defaultdict(Counter))
for e in tr:
    for k, v in feats(e).items():
        if v is not None:
            tab[k][v][e["answer"]] += 1
base = {}
for n in test_names:
    rows = files[n]
    sc = Counter()
    for e in rows:
        lines, w, _ = parse(e["prompt"])
        f = feats(e)
        for k, v in f.items():
            if v is None:
                continue
            guess = (tab[k].get(v) or Counter({0: 1})).most_common(1)[0][0]
            sc[k] += guess == e["answer"]
        sc["lines with the word (yes/no rule, no learning)"] += sum(cnt(w, l) > 0 for l in lines) == e["answer"]
        sc["letters match anywhere (no word edges, rule)"] += " ".join(lines).lower().count(w) == e["answer"]
    base[n] = {k: round(v / len(rows), 4) for k, v in sc.items()}
    # share of answers >=2 that have two copies in one line
    dbl = [max(cnt(parse(e["prompt"])[1], l) for l in parse(e["prompt"])[0]) >= 2 for e in rows if e["answer"] >= 2]
    base[n]["share of answers>=2 with 2+ copies in one line"] = round(sum(dbl) / max(len(dbl), 1), 3)
    print(n, base[n], flush=True)
R["4_dumb_rules"] = base
json.dump(R, open(OUT, "w"), indent=1)
print("DONE")
