r"""Length check of the MoE v2 data against max_seq_len 512 (and 1024). Read-only: changes no data.

Counts tokens per row the way training sees them: BOS + prompt + completion + EOS (= +2).
usage:  .venv\Scripts\python.exe runs\moe_data_v2_check\check_lengths.py
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer

TOK = "assets/tokenizers/english_bytebpe_8k.json"
FILES = ["output/moe_sft_mix_v2/train.jsonl", "output/moe_sft_mix_v2/dev.jsonl",
         "output/moe_task_mix_v2/train.jsonl", "output/moe_task_mix_v2/dev.jsonl",
         "output/moe_task_mix_v2/test_mix_seen.jsonl", "output/moe_task_mix_v2/test_mix_new_pair.jsonl",
         "output/moe_task_mix_v2/test_mix_new_triple.jsonl", "output/moe_task_mix_v2/test_mix_swapped.jsonl",
         "output/moe_base_mix_v2/base_text.jsonl"]
tok = None


def init():
    global tok
    tok = load_tokenizer(TOK)


def length(line):
    r = json.loads(line)
    text = r["text"] if "text" in r else r["prompt"] + r["completion"]
    return r.get("task", "?"), len(tok.encode(text, add_special_tokens=False)) + 2


if __name__ == "__main__":
    with Pool(12, initializer=init) as pool:
        for path in FILES:
            with open(path, encoding="utf-8") as f:
                res = pool.map(length, f, chunksize=2000)
            by = defaultdict(list)
            for t, n in res:
                by[t].append(n)
            print(f"\n== {path}  ({len(res):,} rows)", flush=True)
            print(f"   {'task':9s} {'rows':>8s} {'mean':>6s} {'p99':>5s} {'max':>5s} {'>500':>6s} {'>512':>6s} {'>1024':>6s}")
            for t in sorted(by) + ["ALL"]:
                v = sorted(by[t] if t != "ALL" else [n for _, n in res])
                print(f"   {t:9s} {len(v):8,d} {sum(v)/len(v):6.0f} {v[int(.99*(len(v)-1))]:5d} {v[-1]:5d} "
                      f"{sum(n > 500 for n in v):6d} {sum(n > 512 for n in v):6d} {sum(n > 1024 for n in v):6d}", flush=True)
    print("\nDONE")
