r"""REASONING v4 checks (CPU, a few seconds): the graded token, the weight that makes "always 0" worthless,
advantages per line, fair questions, and that one step really makes the right count more likely.
run from the project folder:  .venv\Scripts\python.exe runs\reasoning_checks\check_reasoning_v4.py
"""
import collections
import json
import re
import sys

import torch

sys.path.insert(0, ".")
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v4 import grade_lines, line_advantages, zeros_per_one

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
truth = [0, 1, 0]
right = "<think> line 1 has 0, total 0. line 2 has 1, total 1. line 3 has 0, total 1. </think> Answer: 1"
wrong = "<think> line 1 has 1, total 1. line 2 has 0, total 1. line 3 has 0, total 1. </think> Answer: 1"
pieces = [token_pieces(tok, tok.encode(t, add_special_tokens=False)) for t in (right, wrong)]
assert all("".join(p) == t for p, t in zip(pieces, (right, wrong)))

# --- the graded token is the one where the count is picked: " " for 0, " 1" for 1 ---
g_right, g_wrong = grade_lines(right, truth, pieces[0]), grade_lines(wrong, truth, pieces[1])
assert [pieces[0][k] for _, k, _ in g_right] == [" ", " 1", " "]
assert [pieces[1][k] for _, k, _ in g_wrong] == [" 1", " ", " "]
assert [r for _, _, r in g_right] == [True, True, True]
assert [r for _, _, r in g_wrong] == [False, False, True]       # the right final number does not hide wrong lines
print("graded tokens OK")

# --- "always 0" and "always 1" are worth the same, so only reading the line pays ---
truths = [[0, 1, 0], [1, 0, 1, 0], [0, 0, 0], [0, 1, 0, 0, 0]]
w = zeros_per_one(truths)
counts = [c for q in truths for c in q]
assert abs(w * counts.count(1) - 1.0 * counts.count(0)) < 1e-9
print(f"weight OK ({w:.2f})")

# --- advantages: right minus the average, times the weight on lines with the word; made-up lines are -1 ---
N = max(len(p) for p in pieces)
A = line_advantages([g_right, g_wrong], truth, N, weight=1.5)
assert [round(A[0, k].item(), 2) for _, k, _ in g_right] == [0.5, 0.75, 0.0]
assert [round(A[1, k].item(), 2) for _, k, _ in g_wrong] == [-0.5, -0.75, 0.0]
assert (A != 0).sum().item() == 4                               # nothing on any other token
extra = right.replace(" </think>", " line 4 has 0, total 1. </think>")
p4 = token_pieces(tok, tok.encode(extra, add_special_tokens=False))
A4 = line_advantages([grade_lines(extra, truth, p4)], truth, len(p4), weight=1.5)
assert A4.min().item() == -1.0 and (A4 != 0).sum().item() == 1
print("advantages OK")

# --- one step on a tiny model: the right counts become more likely, the wrong ones less likely ---
torch.manual_seed(0)
tiny = TransformerLanguageModel(ModelConfig(vocab_size=tok.vocab_size, d_model=32, num_layers=1, num_heads=2,
                                            d_ff=64, dropout=0.0, max_seq_len=128, tie_word_embeddings=False))
prompt = [1, 40, 41, 42]
ids = [tok.encode(t, add_special_tokens=False) for t in (right, wrong)]
seqs = torch.tensor([prompt + i + [0] * (N - len(i)) for i in ids])       # the shorter one is padded
mask = torch.tensor([[1.0] * len(i) + [0.0] * (N - len(i)) for i in ids])
before = completion_logprobs(tiny, seqs, len(prompt)).detach()
opt = torch.optim.SGD(tiny.parameters(), lr=0.5)
loss, _ = grpo_token_loss(completion_logprobs(tiny, seqs, len(prompt)), before, A, mask, beta=0.0, length=64)
loss.backward()
opt.step()
after = completion_logprobs(tiny, seqs, len(prompt)).detach()
line2_right, line2_wrong = g_right[1][1], g_wrong[1][1]
assert after[0, line2_right] - before[0, line2_right] > after[1, line2_wrong] - before[1, line2_wrong]
print("learning direction OK")

# --- fair questions: every (word, number of lines) has each answer equally often, and no question is in two files ---
try:
    files = {s: [json.loads(x) for x in open(f"output/reasoning_fair/{s}.jsonl", encoding="utf-8")] for s in ("train", "dev", "test")}
except FileNotFoundError:
    print("fair questions: not made yet, skipped")
else:
    for name, data in files.items():
        boxes = collections.Counter((re.search(r'Question: .* the word "([a-z]+)"', ex["prompt"]).group(1), ex["prompt"].count("\n") - 1, ex["answer"]) for ex in data)
        assert len(set(boxes.values())) == 1 and len(boxes) % 4 == 0
        print(f"  {name}: {len(data)} questions, {len(boxes) // 4} (word, lines) pairs x 4 answers x {next(iter(boxes.values()))}")
    prompts = [{ex["prompt"] for ex in d} for d in files.values()]
    assert not (prompts[0] & prompts[1] or prompts[0] & prompts[2] or prompts[1] & prompts[2])
    print("fair questions OK")
print("PASS")
