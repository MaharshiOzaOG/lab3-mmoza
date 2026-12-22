r"""REASONING v2 checks (CPU, a few seconds): step scores, token alignment, per-step advantages.
run from the project folder:  .venv\Scripts\python.exe runs\reasoning_checks\check_reasoning_v2.py
"""
import sys

import torch

sys.path.insert(0, ".")
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.process_rewards import gold_counts, score_steps, step_advantages, token_pieces

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
gold = "<think> line 1 has 0, total 0. line 2 has 1, total 1. line 3 has 0, total 1. </think> Answer: 1"
truth = gold_counts(gold)
assert truth == [0, 1, 0]

# --- step scores: 2 = count and total right ---
assert [s[0] for s in score_steps(gold, truth)] == [2, 2, 2]
wrong = "<think> line 1 has 0, total 0. line 2 has 2, total 2. line 3 has 0, total 2. </think> Answer: 2"
assert [s[0] for s in score_steps(wrong, truth)] == [2, 1, 2]       # line 2: count wrong, adding right
bad_add = "<think> line 1 has 0, total 0. line 2 has 1, total 3. line 3 has 0, total 3. </think> Answer: 3"
assert [s[0] for s in score_steps(bad_add, truth)] == [2, 1, 2]     # line 2: count right, adding wrong
print("step scores OK")

# --- tokens are matched to the right step, and only the wrong step gets a different advantage ---
texts = [gold, wrong]
ids = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in texts]
pieces = [token_pieces(tok, i) for i in ids]
assert "".join(pieces[0]) == gold
N = max(len(i) for i in ids)
A = step_advantages([score_steps(t, truth) for t in texts], pieces, N)
marked = "".join(p for p, a in zip(pieces[1], A[1].tolist()) if a != 0)
print("tokens with an advantage in the wrong attempt:", repr(marked))
assert marked.strip() == "line 2 has 2, total 2."
assert (A[0] > 0).any() and (A[1] < 0).any() and A[0].sum() > 0 > A[1].sum()
print("per-step advantages OK")

# --- loss is 0 when nothing differs ---
lp = torch.randn(2, N)
loss, kl = grpo_token_loss(lp, lp.clone(), torch.zeros(2, N), torch.ones(2, N))
assert abs(loss.item()) < 1e-6 and kl.item() < 1e-6
print("PASS")
