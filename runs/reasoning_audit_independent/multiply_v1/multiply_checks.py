"""Independent pre-training audit of output/multiply_v1. Own code; only the tokenizer comes from the project.
usage: python multiply_checks.py <multiply folder> <out json>"""
import glob, json, os, random, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/home/user/audit/checks")
from common import TOK
F, OUT = sys.argv[1], sys.argv[2]
files = {os.path.relpath(f, F)[:-6]: [json.loads(l) for l in open(f, encoding="utf-8")] for f in sorted(glob.glob(F + "/**/*.jsonl", recursive=True))}
R = {}
num = lambda q: tuple(int(x) for x in re.fullmatch(r"Question: (\d+) x (\d+) = \?\n", q["prompt"]).groups())

def write(a, b):
    """The whole correct text, rebuilt from the rules in the plan (long multiplication)."""
    out, rows = [], []
    for k, d in enumerate(str(b)[::-1]):
        c, bits = 0, []
        for x in str(a)[::-1]:
            p = int(x) * int(d); t = p + c
            bits.append(f"{x}x{d}={p}" + (f"+{c}={t}" if c else "") + f" w{t % 10} c{t // 10}.")
            c = t // 10
        r = a * int(d); rows.append(r * 10 ** k)
        out.append(f"row {d}: " + " ".join(bits) + (f" row {r} then {'0' * k} -> {r * 10 ** k}." if k else f" row {r}."))
    if len(rows) > 1:
        c, cols = 0, []
        for i in range(max(len(str(r)) for r in rows)):
            ds = [r // 10 ** i % 10 for r in rows] + ([c] if c else [])
            cols.append(f"col {i + 1}: {'+'.join(map(str, ds))}={sum(ds)} w{sum(ds) % 10} c{sum(ds) // 10}.")
            c = sum(ds) // 10
        out.append("add: " + " + ".join(map(str, rows)) + ". " + " ".join(cols) + f" = {a * b}.")
    return "<think> " + "\n".join(out) + f" </think> Answer: {a * b}"

bad = Counter(); ex = []
for n, rows in files.items():
    for q in rows:
        a, b = num(q)
        if q["completion"] != write(a, b) or q["answer"] != a * b:
            bad[n] += 1
            if len(ex) < 3: ex.append([a, b, q["completion"], write(a, b)])
R["1_text_differs_from_my_rebuild"] = {"questions": sum(map(len, files.values())), "different": sum(bad.values()), "where": dict(bad), "examples": ex}

train = {n[:3]: [num(q) for q in d] for n, d in files.items() if n.endswith("/train")}
allp = {p for d in train.values() for p in d}
both = allp | {(b, a) for a, b in allp}
rows_seen = {(a, int(d)) for a, b in allp for d in str(b)}
special = lambda n: 70 <= n <= 79 or 900 <= n <= 999 or "55" in str(n)
tests = {n: [num(q) for q in d] for n, d in files.items() if not n.endswith("/train") and not n.endswith("train_sample")}
R["2_leaks"] = {"pairs_in_train": len(allp), "held_out_numbers_in_train": sum(special(a) or special(b) for a, b in allp)}
for n, ps in tests.items():
    R["2_leaks"][n] = {"n": len(ps), "pair_in_train_either_order": sum(p in both for p in ps),
                       "is_a_row_in_train": sum(p in rows_seen or p[::-1] in rows_seen for p in ps),
                       "all_its_rows_already_written_in_train": round(sum(all((a, int(d)) in rows_seen for d in str(b)) for a, b in ps) / len(ps), 3)}
sm = files["2x2/train_sample"]; R["2_leaks"]["train_sample_is_subset_of_train"] = all(num(q) in allp for q in sm)

def easy(a, b):
    nc = sum(int(x) * int(y) % 10 * 10 ** (i + j) for i, x in enumerate(str(a)[::-1]) for j, y in enumerate(str(b)[::-1]))
    f = lambda n: int(str(n)[0]) * 10 ** (len(str(n)) - 1)
    return a * b in (nc, f(a) * f(b))
def mult_carries(a, b):
    return sum(int(c) > 0 for c in re.findall(r" c(\d)\.", write(a, b)))
rng = random.Random(3); rn = lambda k: rng.randint(10 ** (k - 1), 10 ** k - 1)
dist = {}
for s in ["2x1", "1x2", "2x2", "3x1", "1x3", "3x2", "2x3", "3x3"]:
    da, db = int(s[0]), int(s[2]); rand = [(rn(da), rn(db)) for _ in range(4000)]
    te = tests[s + "/test"]
    dist[s] = {"easy_share_random": round(sum(easy(*p) for p in rand) / 4000, 3), "easy_share_train": round(sum(easy(*p) for p in train[s]) / len(train[s]), 3), "easy_share_test": sum(easy(*p) for p in te) / len(te),
               "avg_carries_random": round(sum(mult_carries(*p) for p in rand) / 4000, 2), "avg_carries_test": round(sum(mult_carries(*p) for p in te) / len(te), 2)}
R["3_carry_choice"] = dist

lens = defaultdict(list)
for n, rows in files.items():
    if n == "test_changes": continue
    for q in rows[:3000]: lens[n[:3]].append(len(TOK.encode(q["completion"], add_special_tokens=False)) + 1)
R["4_answer_tokens"] = {s: {"avg": sum(v) // len(v), "max": max(v), "over_170": round(sum(x > 170 for x in v) / len(v), 3), "over_96": round(sum(x > 96 for x in v) / len(v), 3)} for s, v in lens.items()}
odd = defaultdict(list)
for n in range(1, 1000):
    for tag, s in [("first number", f"Question: {n}"), ("second number", f"Question: 5 x {n}")]:
        t = [TOK.decode([i]) for i in TOK.encode(s, add_special_tokens=False)]
        k = len(str(n)); tail = t[-k:]
        if [x.strip() for x in tail] != list(str(n)): odd[tag].append(n)
R["5_numbers_not_one_token_per_digit"] = {k: {"count": len(v), "list": v[:40]} for k, v in odd.items()}
R["5b_how_digits_start"] = {f"Question: {d}4": [TOK.decode([i]) for i in TOK.encode(f"Question: {d}4", add_special_tokens=False)][-3:] for d in range(1, 10)}
om = set(odd["first number"])
R["5c_share_of_questions_with_such_a_number"] = {n: round(sum(p[0] in om or p[1] in om for p in ps) / len(ps), 3) for n, ps in {**{k + "/train": v for k, v in train.items()}, **tests}.items()}
R["6_test_changes"] = {"kinds": dict(Counter(q["change"] for q in files["test_changes"])), "wrong_before": sum(q["before"][0] * q["before"][1] != q["before"][2] for q in files["test_changes"])}
json.dump(R, open(OUT, "w"), indent=1); print(json.dumps(R, indent=1))
