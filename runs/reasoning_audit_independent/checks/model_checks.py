"""Independent model checks on CPU. usage: python model_checks.py <out json>"""
import json, random, re, sys, time
from collections import Counter, defaultdict
from common import *

OUT = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
MODELS = {
    "SFT fair (step_6000)": f"{PROJ}/checkpoints/reasoning_sft_fair/step_6000.pt",
    "SFT v6 same time": f"{PROJ}/checkpoints/reasoning_sft_v6_same_time/best_model.pt",
    "GRPO v6": f"{PROJ}/checkpoints/reasoning_rl_v6_short1/best_model.pt",
}
# FRESH slices: the other thread's proof scripts used only the first 300-1000 questions of each test file.
SETS = {
    "v6_short test (fresh slice)": load_jsonl(f"{PROJ}/output/reasoning_v6_short/test.jsonl")[2000:2000 + N],
    "fair test (fresh slice)": load_jsonl(f"{PROJ}/output/reasoning_fair/test.jsonl")[2000:2000 + N],
    "new words test (fresh slice)": load_jsonl(f"{PROJ}/output/reasoning_fair_new_words/test.jsonl")[2000:2000 + N],
    "long 6-8 lines, answers 0-5 (never trained)": load_jsonl(f"{PROJ}/output/reasoning_fair_long/test.jsonl")[2000:2000 + N // 2],
}
NONSENSE = ["blicket", "zorp", "mimsy", "dax", "wug"]


def insert(lines, word, rng, line=None):
    i = rng.randrange(len(lines)) if line is None else line
    ws = lines[i].split(" ")
    k = rng.randint(1, max(len(ws) - 1, 1))
    return lines[:i] + [" ".join(ws[:k] + [word] + ws[k:])] + lines[i + 1:]


def remove_all(lines, word):
    return [re.sub(rf"(?i)(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])\s?", "", l).strip() for l in lines]


def break_tests(ex, rng):
    lines, w = parse(ex["prompt"])
    n = ex["answer"]
    t = {}
    # MUST STAY
    t["stay: plural/longer word added (e.g. 'dogs' for 'dog')"] = make(insert(lines, w + "s", rng), w)
    if n >= 1:
        places = [(i, m.span()) for i, l in enumerate(lines) for m in re.finditer(rf"(?i)(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", l)]
        i, (s, e) = rng.choice(places)
        up = lines[:i] + [lines[i][:s] + lines[i][s:e].upper() + lines[i][e:]] + lines[i + 1:]
        t["stay: one copy in CAPITALS"] = make(up, w)
        new = rng.choice(NONSENSE)
        ren = [re.sub(rf"(?i)(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", new, l) for l in lines]
        t["stay: word renamed to a made-up word"] = make(ren, new)
        bare = remove_all(lines, w)
        j = rng.randrange(len(lines))
        one = bare
        for _ in range(n):
            one = insert(one, w, rng, line=j)
        t["stay: all copies moved into one line"] = make(one, w)
    # MUST MOVE
    if n <= 3:
        more = lines
        for _ in range(4 - n):
            more = insert(more, w, rng)
        t["move: 4 copies (more than ever trained)"] = make(more, w)
        more = insert(more, w, rng)
        t["move: 5 copies (more than ever trained)"] = make(more, w)
    if n >= 1:
        t["move: every copy removed -> 0"] = make(remove_all(lines, w), w)
    return t


def summarize(texts, qs):
    ans = [answer_of(x) for x in texts]
    right = [a == q["answer"] for a, q in zip(ans, qs)]
    exact = [x.strip() == q["completion"] for x, q in zip(texts, qs)]
    consistent = []
    lucky = 0
    for x, q, a, r, e in zip(texts, qs, ans, right, exact):
        st = steps_of(x)
        consistent.append(a is not None and sum(st) == a)
        lucky += r and not e
    return {"n": len(qs), "answer_right": round(sum(right) / len(qs), 4),
            "every_step_right": round(sum(exact) / len(qs), 4),
            "answer_equals_sum_of_its_own_steps": round(sum(consistent) / len(qs), 4),
            "right_answer_but_some_step_wrong": lucky,
            "no_answer_written": sum(a is None for a in ans)}


R = {"note": "fresh test slices (index 2000+), my own decoder and scorer", "models": {}}
t0 = time.time()
for name, path in MODELS.items():
    model, ck = load_model(path)
    res = {"checkpoint": path, "step": ck.get("step"), "sets": {}}
    # 0. my plain no-cache decoder == batched cache decoder (eval really generates from the prompt only)
    probe = SETS["v6_short test (fresh slice)"][:12]
    a = [greedy_nocache(model, ids_of(q["prompt"])) for q in probe]
    b = greedy_batch(model, [ids_of(q["prompt"]) for q in probe])
    res["nocache_equals_batched"] = f"{sum(x == y for x, y in zip(a, b))} of {len(a)}"
    # 1. accuracy on fresh slices
    for sname, qs in SETS.items():
        texts = greedy_batch(model, [ids_of(q["prompt"]) for q in qs])
        s = summarize(texts, qs)
        by = defaultdict(list)
        for x, q in zip(texts, qs):
            key = f"answer {q['answer']}" + (" (a line has 2+)" if max(make(*parse(q["prompt"]))["per_line"]) >= 2 else "")
            by[key].append(answer_of(x) == q["answer"])
        s["by_true_answer"] = {k: f"{sum(v) / len(v):.3f} of {len(v)}" for k, v in sorted(by.items())}
        res["sets"][sname] = s
        print(name, sname, s, f"{time.time() - t0:.0f}s", flush=True)
    # 2. break-it tests (my own changes), on the fresh v6 slice
    rng = random.Random(1)
    rows = []
    for i, q in enumerate(SETS["v6_short test (fresh slice)"]):
        for test, nq in break_tests(q, rng).items():
            rows.append((i, test, nq))
    orig = SETS["v6_short test (fresh slice)"]
    o_texts = greedy_batch(model, [ids_of(q["prompt"]) for q in orig])
    o_ans = [answer_of(x) for x in o_texts]
    texts = greedy_batch(model, [ids_of(nq["prompt"]) for _, _, nq in rows])
    bt = defaultdict(lambda: [0, 0, 0])
    examples = {}
    for (i, test, nq), x in zip(rows, texts):
        got = answer_of(x)
        bt[test][0] += 1
        bt[test][1] += got == nq["answer"]
        bt[test][2] += (got == nq["answer"]) and (o_ans[i] == orig[i]["answer"])
        if got != nq["answer"] and test not in examples:
            examples[test] = {"prompt": nq["prompt"], "model": x, "truth": nq["answer"]}
    res["break_it"] = {k: {"n": v[0], "new_answer_right": round(v[1] / v[0], 4), "both_right": round(v[2] / v[0], 4)}
                       for k, v in sorted(bt.items())}
    res["break_it_failure_examples"] = examples
    print(name, json.dumps(res["break_it"], indent=1), flush=True)
    # 3. does the answer FOLLOW the written steps? Force one wrong step, let the model finish.
    follow = Counter()
    for q in orig:
        if q["answer"] < 1:
            continue
        per = make(*parse(q["prompt"]))["per_line"]
        k = next(i for i, c in enumerate(per) if c > 0)
        pre = "<think> " + " ".join(f"line {i + 1} has {per[i]}, total {sum(per[:i + 1])}." for i in range(k))
        pre = (pre + " " if k else pre) + f"line {k + 1} has {per[k] + 1},"
        x = greedy_batch(model, [ids_of(q["prompt"]) + TOK.encode(pre, add_special_tokens=False)])[0]
        got = answer_of(x)
        follow["follows the forced step (truth + 1)" if got == q["answer"] + 1 else
               "ignores it (true answer)" if got == q["answer"] else "something else"] += 1
    res["forced_wrong_step"] = dict(follow)
    print(name, dict(follow), flush=True)
    R["models"][name] = res
    json.dump(R, open(OUT, "w"), indent=1)
print("DONE", f"{time.time() - t0:.0f}s")
