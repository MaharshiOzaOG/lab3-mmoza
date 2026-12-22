r"""Checks of the MoE mixes (CPU, about a minute): every block is a real question with its own answer,
no dev or test question in any training text, kept-out mixes and words stay out, token limits.

usage:  .venv\Scripts\python.exe runs\reasoning_checks\check_moe_mix.py
"""
import glob
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

TASK_OF = lambda f: "count" if "reasoning_v8b" in f else "multiply" if "multiply_v1" in f else None
L = lambda f: [{"task": TASK_OF(str(f)), **json.loads(x)} if TASK_OF(str(f)) else json.loads(x) for x in open(f, encoding="utf-8")]
BLOCK = re.compile(r"\[(\d)\] ")


def split_mix(m):
    """A mix back into its questions: [(prompt, steps, answer)]"""
    prompts = [p for p in BLOCK.split(m["prompt"])[2::2]]
    think, answer = m["completion"][len("<think> "):].split(" </think> Answer: ")
    steps = [s.strip() for s in BLOCK.split(think)[2::2]]
    answers = [a.strip() for a in BLOCK.split(answer)[2::2]]
    return list(zip(prompts, steps, answers))


def question_of(text):
    """Every single question inside a training text, as its prompt."""
    if text.startswith("[1] "):
        return [p for p, _, _ in split_mix({"prompt": text.split("<think>")[0], "completion": "<think>" + text.split("<think>", 1)[1]})]
    return [text.split("<think>")[0]] if "<think>" in text else []


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def size(r):
    return len(tok.encode(r.get("prompt", "") + r.get("completion", r.get("text", "")), add_special_tokens=False)) + 2


def init():
    global tok
    tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")


if __name__ == "__main__":
    init()
    bad = Counter()
    # ---------- every dev and test question of every task ----------
    held_out_q = {}
    for f in ["output/reasoning_v8b/dev.jsonl", *glob.glob("output/reasoning_v8b/test_*.jsonl"),
              *[f for t in ("where", "who", "wordmath") for f in glob.glob(f"output/task_{t}_v1/*.jsonl") if "train" not in f and "familiar" not in f],
              *[f for f in glob.glob("output/multiply_v1/**/*.jsonl", recursive=True) if "train" not in f]]:
        for q in L(f):
            held_out_q[q["prompt"]] = f
    familiar = {q["prompt"] for t in ("where", "who", "wordmath") for q in L(f"output/task_{t}_v1/test_familiar_words.jsonl")}
    pool_train = {q["prompt"]: q for f in ["output/reasoning_v8b/train.jsonl", *[f"output/task_{t}_v1/train.jsonl" for t in ("where", "who", "wordmath")],
                                         *[f"output/multiply_v1/{s}/train.jsonl" for s in ("1x1", "2x1", "1x2", "2x2")]] for q in L(f)}
    pool_all = {**pool_train, **{q["prompt"]: q for f in held_out_q.values() for q in L(f)}}
    words_kept = set()
    for t in ("where", "who", "wordmath"):
        for kind in json.load(open(f"output/task_{t}_v1/words.json")).values():
            words_kept |= {w.lower() for split in ("dev", "test") for w in kind[split]}
    count_kept = {w for k, v in json.load(open("output/reasoning_v8b/kept_out_words.json")).items() for w in v}

    # ---------- the task mixes ----------
    print("===== task mixes")
    mix = {Path(f).stem: L(f) for f in sorted(glob.glob("output/moe_task_mix_v2/*.jsonl"))}
    for name, rows in mix.items():
        wrong = 0
        for m in rows:
            for (p, steps, answer), t, a in zip(split_mix(m), m["tasks"], m["answers"]):
                q = pool_all.get(p)
                if not q or q["task"] != t or q["completion"] != f"<think> {steps} </think> Answer: {answer}" or str(a) != answer:
                    wrong += 1
        kinds = Counter("+".join(sorted(m["tasks"])) for m in rows)
        new_pair = sum({"where", "wordmath"} <= set(m["tasks"]) for m in rows)
        new_triple = sum(sorted(m["tasks"]) == ["count", "who", "wordmath"] for m in rows)
        from_test = sum(p in held_out_q for m in rows for p, _, _ in split_mix(m))
        copy_first = sum(str(a) == str(m["answers"][0]) for m in rows for a in m["answers"][1:]) / sum(len(m["answers"]) - 1 for m in rows)
        print(f"{name:22s} {len(rows):6d} rows  wrong blocks {wrong}  where+wordmath {new_pair}  count+who+wordmath {new_triple}  "
              f"blocks from dev/test {from_test}  longest {max(map(size, rows))} tokens  'copy answer 1' right {copy_first:.0%}  mixes: {len(kinds)}")
        bad["wrong blocks"] += wrong
        if name == "train":
            bad["kept-out mix in training"] += new_pair + new_triple
            bad["dev/test question in a training mix"] += from_test
    swapped_ok = sum(m["answers"] == m["before"][::-1] for m in mix["test_mix_swapped"])
    print(f"swapped test: answers follow their block in {swapped_ok} of {len(mix['test_mix_swapped'])}")

    # ---------- fine-tuning set and base text ----------
    sft = L("output/moe_sft_mix_v2/train.jsonl")
    dev = L("output/moe_sft_mix_v2/dev.jsonl")
    base = L("output/moe_base_mix_v2/base_text.jsonl")
    print("\n===== fine-tuning set:", len(sft), "rows", {k: f"{v / len(sft):.1%}" for k, v in Counter(r["task"] for r in sft).most_common()})
    with Pool(12, initializer=init) as pool:
        sft_sizes = pool.map(size, sft, chunksize=2000)
        base_sizes = pool.map(size, base, chunksize=2000)
        sft_words = set().union(*pool.map(words, [r["prompt"] + r["completion"] for r in sft], chunksize=2000))
        base_words = Counter(w for ws in pool.map(words, [r["text"] for r in base], chunksize=2000) for w in ws)
    print("longest row:", max(sft_sizes), "tokens; over 500:", sum(s > 500 for s in sft_sizes))
    bad["row over 500 tokens"] += sum(s > 500 for s in sft_sizes)
    sft_q = [p for r in sft if r["task"] != "story" for p in question_of(r["prompt"] + r["completion"])]
    print("dev/test questions inside it:", sum(p in held_out_q for p in sft_q), "| questions that are not real training questions:", sum(p not in pool_train for p in sft_q))
    bad["dev/test question in fine-tuning"] += sum(p in held_out_q for p in sft_q) + sum(p not in pool_train for p in sft_q)
    print("dev rows also in training:", len({r["prompt"] + r["completion"] for r in dev} & {r["prompt"] + r["completion"] for r in sft}))
    print("kept-out names and words (dev + test) inside it:", len(words_kept & sft_words), sorted(words_kept & sft_words)[:10])
    bad["kept-out name in fine-tuning"] += len(words_kept & sft_words)

    total = sum(base_sizes)
    task_part = sum(s for s, r in zip(base_sizes, base) if r["task"] != "story")
    print(f"\n===== base text: {len(base):,} rows, {total:,} tokens, task text {task_part / total:.1%}, rows over 512 tokens: {sum(s > 512 for s in base_sizes)}")
    print("   by task:", {t: f"{sum(s for s, r in zip(base_sizes, base) if r['task'] == t):,}" for t in Counter(r["task"] for r in base)})
    base_q = [p for r in base if r["task"] != "story" for p in question_of(r["text"])]
    print("dev/test questions inside it:", sum(p in held_out_q for p in base_q), "| not real training questions:", sum(p not in pool_train for p in base_q))
    bad["dev/test question in base"] += sum(p in held_out_q for p in base_q) + sum(p not in pool_train for p in base_q)
    print("kept-out names and words of the 3 new tasks inside it:", sum(base_words[w] > 0 for w in words_kept), sorted(w for w in words_kept if base_words[w])[:10])
    bad["kept-out name in base"] += sum(base_words[w] > 0 for w in words_kept)
    bad["row over 500 tokens"] += sum(s > 500 for s in base_sizes)
    print(f"counting test words inside the base STORIES (known: TinyStories words): {sum(base_words[w] > 0 for w in count_kept)} of {len(count_kept)}")
    print("not plain ASCII:", sum(not (r.get('text') or r['prompt'] + r['completion']).isascii() for r in base + sft))
    mult = re.compile(r"Question: (\d+) x (\d+) = \?")
    held_pairs = {tuple(sorted(map(int, mult.search(p).groups()))) for p in held_out_q if mult.search(p)}
    train_pairs = {tuple(sorted(map(int, x))) for r in base + sft for x in mult.findall(r.get("text") or r["prompt"])}
    print("multiply dev/test pairs in training, either order:", len(held_pairs & train_pairs))
    bad["multiply pair leak"] += len(held_pairs & train_pairs)
    print("\nPROBLEMS:", {k: v for k, v in bad.items() if v} or "none")
    print("DONE")
