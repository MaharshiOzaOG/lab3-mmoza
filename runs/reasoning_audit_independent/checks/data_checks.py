"""Independent data checks for the reasoning counting sets (written from scratch, does not import the project's code).
usage: python -I data_checks.py <project folder> <out json>
"""
import json, re, sys, random
from collections import Counter, defaultdict

root, out_path = sys.argv[1], sys.argv[2]
SETS = {
    "fair": ["train", "dev", "test"],
    "v6_short": ["train", "dev", "test"],
    "fair_long": ["train", "dev", "test"],
    "fair_new_words": ["test"],
}
FOLDER = {"fair": "reasoning_fair", "v6_short": "reasoning_v6_short", "fair_long": "reasoning_fair_long",
          "fair_new_words": "reasoning_fair_new_words"}
Q = re.compile(r'\nQuestion: How many times does the word "([^"]+)" appear\?\n$')


def load(s, split):
    return [json.loads(l) for l in open(f"{root}/output/{FOLDER[s]}/{split}.jsonl", encoding="utf-8")]


def parse(ex):
    p = ex["prompt"]
    m = Q.search(p)
    story = p[: m.start()]
    lines = []
    for i, l in enumerate(story.split("\n")):
        num, rest = l.split(". ", 1)
        assert int(num) == i + 1
        lines.append(rest)
    return lines, m.group(1)


def my_count(word, line):
    # my own rule: split the lowercased line into runs of letters, count exact matches
    return sum(1 for t in re.findall(r"[a-z]+", line.lower()) if t == word)


R = {}
data = {(s, sp): load(s, sp) for s, sps in SETS.items() for sp in sps}

# 1. answers and steps re-derived
chk = {}
for (s, sp), rows in data.items():
    bad_ans = bad_steps = num_in_prompt = ans_in_prompt = 0
    disagree_examples = []
    for ex in rows:
        lines, w = parse(ex)
        per = [my_count(w, l) for l in lines]
        if sum(per) != ex["answer"]:
            bad_ans += 1
            if len(disagree_examples) < 3:
                disagree_examples.append({"word": w, "lines": lines, "theirs": ex["answer"], "mine": sum(per)})
        tot, steps = 0, []
        for i, c in enumerate(per):
            tot += c
            steps.append(f"line {i + 1} has {c}, total {tot}.")
        if ex["completion"] != "<think> " + " ".join(steps) + f" </think> Answer: {tot}":
            bad_steps += 1
        if "Answer" in ex["prompt"] or "<think>" in ex["prompt"] or "total" in ex["prompt"].split("Question:")[0][-0:] and False:
            ans_in_prompt += 1
    chk[f"{s}/{sp}"] = {"n": len(rows), "answer_differs_from_my_count": bad_ans, "steps_differ": bad_steps,
                        "prompt_contains_answer_markers": ans_in_prompt, "examples": disagree_examples}
R["1_recount"] = chk
print(json.dumps(chk, indent=1)[:3000], flush=True)

# 2. balance
bal = {}
for (s, sp), rows in data.items():
    by_ans = Counter(ex["answer"] for ex in rows)
    per_word = defaultdict(Counter)
    per_len = defaultdict(Counter)
    for ex in rows:
        lines, w = parse(ex)
        per_word[w][ex["answer"]] += 1
        per_len[len(lines)][ex["answer"]] += 1
    unbalanced_words = sum(1 for w, c in per_word.items() if len(set(c.values())) > 1 or len(c) != len(by_ans))
    bal[f"{s}/{sp}"] = {"answers": dict(sorted(by_ans.items())), "words": len(per_word),
                        "words_not_perfectly_balanced": unbalanced_words,
                        "answers_by_number_of_lines": {k: dict(sorted(v.items())) for k, v in sorted(per_len.items())}}
R["2_balance"] = bal
print(json.dumps(bal, indent=1)[:2500], flush=True)


# 3. dumb baselines: lookup table learned on train, scored on test (majority answer per feature value)
def feats(ex):
    lines, w = parse(ex)
    story = " ".join(lines)
    low = story.lower()
    pres = [int(my_count(w, l) > 0) for l in lines]
    ntok = len(re.findall(r"[a-z]+", low))
    return {
        "word": (w,),
        "word+lines": (w, len(lines)),
        "lines+length": (len(lines), ntok // 5),
        "word_there_at_all": (sum(pres) > 0,),
        "there+lines+length": (sum(pres) > 0, len(lines), ntok // 5),
        "which_lines_have_it(yes/no)": tuple(pres),
        "substring_count(no word edges)": (low.count(w),),
        "case_sensitive_count": (len(re.findall(rf"\b{re.escape(w)}\b", story)),),
        "space_split_count": (sum(1 for t in story.lower().split() if t == w),),
        "word+first_letters_of_lines": (w, tuple(l[:1].lower() for l in lines)),
    }


def baseline(train, test):
    tables = defaultdict(lambda: defaultdict(Counter))
    glob = Counter(ex["answer"] for ex in train)
    for ex in train:
        for k, v in feats(ex).items():
            tables[k][v][ex["answer"]] += 1
    res = {}
    for k in tables:
        right = 0
        for ex in test:
            v = feats(ex)[k]
            c = tables[k].get(v) or glob
            right += c.most_common(1)[0][0] == ex["answer"]
        res[k] = round(right / len(test), 4)
    # direct rules, no learning
    res["RULE substring count"] = round(sum(parse(ex)[0] and " ".join(parse(ex)[0]).lower().count(parse(ex)[1]) == ex["answer"] for ex in test) / len(test), 4)
    res["RULE case-sensitive count"] = round(sum(len(re.findall(rf"\b{re.escape(parse(ex)[1])}\b", " ".join(parse(ex)[0]))) == ex["answer"] for ex in test) / len(test), 4)
    res["RULE space-split count"] = round(sum(sum(1 for t in " ".join(parse(ex)[0]).lower().split() if t == parse(ex)[1]) == ex["answer"] for ex in test) / len(test), 4)
    res["RULE lines-with-word (yes/no)"] = round(sum(sum(my_count(parse(ex)[1], l) > 0 for l in parse(ex)[0]) == ex["answer"] for ex in test) / len(test), 4)
    res["most common answer"] = round(sum(ex["answer"] == glob.most_common(1)[0][0] for ex in test) / len(test), 4)
    return res


base = {}
for s, tr, te in [("fair", "train", "test"), ("v6_short", "train", "test"), ("fair_long", "train", "test"),
                  ("fair_new_words", None, "test")]:
    train = data[(s, tr)] if tr else data[("fair", "train")]
    base[f"{s}: learn on {'fair/train' if not tr else s + '/train'}, score on {te}"] = baseline(train, data[(s, te)])
R["3_baselines"] = base
print(json.dumps(base, indent=1), flush=True)

# 4. overlap
def story_key(ex):
    return " ".join(parse(ex)[0])


def norm(t):
    return " ".join(re.findall(r"[a-z]+", t.lower()))


train_pool = {"fair/train": data[("fair", "train")], "v6_short/train": data[("v6_short", "train")],
              "fair_long/train": data[("fair_long", "train")]}
all_train_stories = set()
all_train_norm = set()
all_train_lines = set()
all_train_q = set()
shingle_index = defaultdict(list)
train_shingles = []
for name, rows in train_pool.items():
    for ex in rows:
        lines, w = parse(ex)
        k = " ".join(lines)
        all_train_stories.add(k)
        all_train_norm.add(norm(k))
        all_train_q.add((norm(k), w))
        for l in lines:
            all_train_lines.add(norm(l))
        toks = norm(k).split()
        sh = {" ".join(toks[i:i + 5]) for i in range(max(1, len(toks) - 4))}
        idx = len(train_shingles)
        train_shingles.append(sh)

# index on shingles (only first-seen count)
inv = defaultdict(list)
for idx, sh in enumerate(train_shingles):
    for s_ in sh:
        inv[s_].append(idx)

ov = {}
rng = random.Random(0)
for (s, sp), rows in data.items():
    if sp == "train":
        continue
    exact = normed = sameq = 0
    line_hits = line_total = 0
    near80 = near50 = 0
    ex_near = []
    sample = rows if len(rows) <= 2500 else rng.sample(rows, 2500)
    for ex in rows:
        lines, w = parse(ex)
        k = " ".join(lines)
        exact += k in all_train_stories
        normed += norm(k) in all_train_norm
        sameq += (norm(k), w) in all_train_q
        for l in lines:
            line_total += 1
            line_hits += norm(l) in all_train_lines
    for ex in sample:
        lines, w = parse(ex)
        toks = norm(" ".join(lines)).split()
        sh = {" ".join(toks[i:i + 5]) for i in range(max(1, len(toks) - 4))}
        cand = Counter()
        for s_ in sh:
            if len(inv[s_]) < 2000:
                for j in inv[s_]:
                    cand[j] += 1
        best = 0.0
        for j, c in cand.most_common(20):
            best = max(best, c / len(sh | train_shingles[j]))
        near80 += best >= 0.8
        near50 += best >= 0.5
        if best >= 0.8 and len(ex_near) < 3:
            ex_near.append(" | ".join(lines))
    ov[f"{s}/{sp}"] = {"n": len(rows), "same_story_exact": exact, "same_story_ignoring_case_punct": normed,
                       "same_story_and_word": sameq,
                       "share_of_lines_seen_in_any_training_story": round(line_hits / line_total, 4),
                       "near_duplicate_sample": len(sample),
                       "near_dup_jaccard>=0.8": near80, "near_dup_jaccard>=0.5": near50, "near_dup_examples": ex_near}
    print(f"{s}/{sp}", ov[f"{s}/{sp}"], flush=True)
R["4_overlap_vs_all_three_train_sets"] = ov

# dev vs test
dt = {}
for s in ["fair", "v6_short", "fair_long"]:
    dk = {norm(story_key(e)) for e in data[(s, "dev")]}
    dt[s] = sum(norm(story_key(e)) in dk for e in data[(s, "test")])
R["4b_dev_test_same_story"] = dt
# new words really new?
trained_words = {parse(e)[1] for s in ["fair", "v6_short", "fair_long"] for e in data[(s, "train")]}
nw = {parse(e)[1] for e in data[("fair_new_words", "test")]}
R["5_new_words"] = {"n_words": len(nw), "also_asked_in_any_train_set": sorted(nw & trained_words)[:50],
                    "count_overlap": len(nw & trained_words)}
print(R["4b_dev_test_same_story"], R["5_new_words"])
json.dump(R, open(out_path, "w"), indent=1)
print("DONE")
