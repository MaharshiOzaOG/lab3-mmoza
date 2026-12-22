"""Stand-in models against the project's own multiply limit + scoring. No training."""
import sys, json, re
sys.path.insert(0, "/home/user/audit/proj")
import torch
from src.tokenizer.loading import load_tokenizer
from src.training.rl.multiply_utils import answer_limit
from src.training.rl.utils import write_batched, score_texts, load_jsonl, prompt_ids
P = "/home/user/audit/proj/"
tok = load_tokenizer(P + "assets/tokenizers/english_bytebpe_8k.json")
class Fake(torch.nn.Module):
    def __init__(s, table): super().__init__(); s.p = torch.nn.Parameter(torch.zeros(1)); s.t = table
    def generate(s, ids, n, do_sample=False):
        rows = [(s.t[tuple(r)] + [tok.eos_token_id] * n)[:n] for r in ids.tolist()]
        return torch.cat([ids, torch.tensor(rows)], 1)
for size in ["2x1", "1x2", "2x2", "3x1", "1x3", "3x2", "2x3", "3x3"]:
    d = load_jsonl(P + f"output/multiply_v1/{size}/test.jsonl"); L = answer_limit(tok, d); res = [L]
    kinds = {"perfect": lambda c: c, "one carry wrong, right answer": lambda c: re.sub(r"c(\d)\.", lambda m: f"c{(int(m[1]) + 1) % 10}.", c, count=1),
             "right steps, wrong answer": lambda c: re.sub(r"Answer: (\d+)", lambda m: f"Answer: {int(m[1]) + 10}", c)}
    for k, f in kinds.items():
        T = {tuple(prompt_ids(tok, q["prompt"])): tok.encode(f(q["completion"]), add_special_tokens=False) for q in d}
        res.append((k, score_texts(write_batched(Fake(T), tok, d, max_new_tokens=L), d)))
    print(size, res)
