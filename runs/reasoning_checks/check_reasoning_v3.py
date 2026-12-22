r"""REASONING v3 checks (CPU, a few seconds): grading by line number, separate count/total digits,
advantages only on those digits, constant-length loss, temperature in the log probs.
run from the project folder:  .venv\Scripts\python.exe runs\reasoning_checks\check_reasoning_v3.py
"""
import sys

import torch

sys.path.insert(0, ".")
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v3 import gold_counts, grade_steps, step_advantages

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
gold = "<think> line 1 has 0, total 0. line 2 has 1, total 1. line 3 has 0, total 1. </think> Answer: 1"
truth = gold_counts(gold)
assert truth == [0, 1, 0]


def grades(text):
    return [(st["line"], st["count_ok"], st["total_ok"]) for st in grade_steps(text, truth)]


# --- grading ---
assert grades(gold) == [(1, True, True), (2, True, True), (3, True, True)]
# wrong count, but the total still goes up by the TRUE count -> total right (answer stays right)
assert grades("<think> line 1 has 0, total 0. line 2 has 2, total 1. line 3 has 0, total 1.")[1] == (2, False, True)
# wrong count carried into the total -> both wrong at line 2; line 3 is still right (+0)
assert grades("<think> line 1 has 0, total 0. line 2 has 2, total 2. line 3 has 0, total 2.") == \
    [(1, True, True), (2, False, False), (3, True, True)]
# a skipped line does not break the lines after it (v2 bug): line 3 is graded as line 3
assert grades("<think> line 1 has 0, total 0. line 3 has 0, total 0.") == [(1, True, True), (3, True, True)]
# a slightly broken step is still found and graded
assert grades("<think> line 1 has 0,total 0. line 2 has 1 , total 1.")[1] == (2, True, True)
# a line that is not in the passage
assert grade_steps("line 4 has 0, total 1.", truth)[0]["real"] is False
print("grading OK")

# --- advantages land only on the count and total digits ---
texts = [gold, "<think> line 1 has 0, total 0. line 2 has 2, total 2. line 3 has 0, total 2. </think> Answer: 2"]
ids = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in texts]
pieces = [token_pieces(tok, i) for i in ids]
N = max(len(i) for i in ids)
A = step_advantages([grade_steps(t, truth) for t in texts], pieces, N)
marked = [(p.strip(), round(a, 2)) for p, a in zip(pieces[1], A[1].tolist()) if a != 0]
print("wrong attempt, tokens with an advantage:", marked)
assert marked == [("2", -0.5), ("2", -0.5)]            # line 2's count and total digits, nothing else
assert [round(a, 2) for a in A[0].tolist() if a != 0] == [0.5, 0.5]
extra = "<think> line 1 has 0, total 0. line 2 has 1, total 1. line 3 has 0, total 1. line 4 has 0, total 1."
e_ids = tok.encode(extra, add_special_tokens=False)
A = step_advantages([grade_steps(extra, truth)], [token_pieces(tok, e_ids)], len(e_ids))
assert A.min().item() == -1.0 and (A < 0).sum().item() >= 2     # made-up line 4: always pushed down
print("advantages OK")

# --- loss: 0 when nothing differs; the constant divisor ---
lp = torch.randn(2, N)
loss, kl = grpo_token_loss(lp, lp.clone(), torch.zeros(2, N), torch.ones(2, N), length=64)
assert abs(loss.item()) < 1e-6 and kl.item() < 1e-6
A = torch.ones(2, N)
loss, _ = grpo_token_loss(lp, lp.clone(), A, torch.ones(2, N), length=64)
assert torch.isclose(loss, -(lp.sum(1) / 64).mean())
print("loss OK")

# --- temperature 1.0 gives the old log probs ---
torch.manual_seed(0)
m = TransformerLanguageModel(ModelConfig(vocab_size=16, d_model=32, num_layers=1, num_heads=2, d_ff=64, dropout=0.0, max_seq_len=16))
seqs = torch.randint(3, 16, (2, 8))
assert torch.allclose(completion_logprobs(m, seqs, 3), completion_logprobs(m, seqs, 3, 1.0))
assert not torch.allclose(completion_logprobs(m, seqs, 3), completion_logprobs(m, seqs, 3, 0.7))
print("PASS")
