r"""REASONING v4 checks (CPU, a few seconds): the first mistake is found at the right token, the advantages
compare only attempts that got that far, one step moves the model the right way, and the questions are fair.
run from the project folder:  .venv\Scripts\python.exe runs\reasoning_checks\check_reasoning_v4.py
"""
import collections
import json
import re
import sys

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import marked_completion
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_token_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.process_rewards_v4 import first_mistake, step_advantages

tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
EOS = tok.eos_token_id
ids = lambda text: tok.encode(text, add_special_tokens=False) + [EOS]
piece = lambda i: tok.decode([i])

prompt = ('1. Timmy had a dog.\n2. His dog was big and his ball was red.\n3. He ran home.\n'
          'Question: How many times does the word "his" appear?\n')
right_text, count = marked_completion(prompt)
assert count == 2 and "His (1) dog" in right_text and "his (2) ball" in right_text
correct = ids(right_text)

# --- the first mistake is exactly the token where the attempt goes wrong ---
missed = ids(right_text.replace("his (2) ball", "his ball").replace("Answer: 2", "Answer: 1"))     # one copy not marked
extra = ids(right_text.replace("a dog.", "a dog (1).").replace("(2)", "(3)").replace("His (1)", "His (2)").replace("Answer: 2", "Answer: 3"))
copied = ids(right_text.replace("ran home", "ran away"))                                            # a wrong word
assert first_mistake(correct, correct) is None
assert (piece(missed[first_mistake(missed, correct)]), piece(correct[first_mistake(missed, correct)])) == (" ball", " ")      # " (1)" is written as " " + "(" + "1" + ")"
assert (piece(extra[first_mistake(extra, correct)]), piece(correct[first_mistake(extra, correct)])) == (" ", ".")
assert piece(copied[first_mistake(copied, correct)]) == " away"
cut = correct[:-3] + [EOS]                                                                          # stopped too early
assert first_mistake(cut, correct) == len(cut) - 1
longer = correct[:-1] + [15, EOS]                                                                   # did not stop
assert first_mistake(longer, correct) == len(correct) - 1
print("first mistake OK")

# --- advantages: only at the places of a first mistake, only for attempts that got that far ---
attempts = [correct, missed, extra, copied]
N = max(map(len, attempts))
A, mistakes = step_advantages(attempts, correct, N)
k_extra, k_missed, k_copied = mistakes[2], mistakes[1], mistakes[3]
assert k_extra < k_missed < k_copied
assert [round(x, 2) for x in A[:, k_extra].tolist()] == [0.25, 0.25, -0.75, 0.25]                   # all 4 got here, 3 right
assert [round(x, 2) for x in A[:, k_missed].tolist()] == [0.33, -0.67, 0.0, 0.33]                   # 3 got here, 2 right
assert [round(x, 2) for x in A[:, k_copied].tolist()] == [0.5, 0.0, 0.0, -0.5]                      # 2 got here, 1 right
assert (A != 0).sum().item() == 4 + 3 + 2
assert step_advantages([correct, correct], correct, N)[0].abs().sum() == 0                          # all right: nothing to learn
short = "<think> line 1 has 0, total 0. line 2 has 2, total 2. line 3 has 0, total 2. </think> Answer: 2"
wrong = "<think> line 1 has 1, total 1. line 2 has 1, total 2. line 3 has 0, total 2. </think> Answer: 2"
k = first_mistake(ids(wrong), ids(short))
assert (piece(ids(short)[k]), piece(ids(wrong)[k])) == (" ", " 1")                                  # short steps work too
print("advantages OK")

# --- one step on a tiny model: right becomes more likely at that place, the mistake less likely ---
torch.manual_seed(0)
tiny = TransformerLanguageModel(ModelConfig(vocab_size=tok.vocab_size, d_model=32, num_layers=1, num_heads=2,
                                            d_ff=64, dropout=0.0, max_seq_len=128, tie_word_embeddings=False))
start = [1, 40, 41, 42]
seqs = torch.tensor([start + t + [0] * (N - len(t)) for t in attempts])
mask = torch.tensor([[1.0] * len(t) + [0.0] * (N - len(t)) for t in attempts])
before = completion_logprobs(tiny, seqs, len(start)).detach()
opt = torch.optim.SGD(tiny.parameters(), lr=0.5)
loss, _ = grpo_token_loss(completion_logprobs(tiny, seqs, len(start)), before, A, mask, beta=0.0, length=64)
loss.backward()
opt.step()
change = completion_logprobs(tiny, seqs, len(start)).detach() - before
for g, k in [(1, k_missed), (2, k_extra), (3, k_copied)]:
    assert change[0, k] > change[g, k]                                                              # attempt 0 is the right one
print("learning direction OK")

# --- fair questions: every (word, number of lines) has each answer equally often, and no question is in two files ---
for folder in ["output/reasoning_fair", "output/reasoning_marked", "output/reasoning_fair_long"]:
    try:
        files = {s: [json.loads(x) for x in open(f"{folder}/{s}.jsonl", encoding="utf-8")] for s in ("train", "dev", "test")}
    except FileNotFoundError:
        print(f"  {folder}: not made yet, skipped")
        continue
    for name, data in files.items():
        boxes = collections.Counter((re.search(r'Question: .* the word "([a-z]+)"', ex["prompt"]).group(1), ex["prompt"].count("\n") - 1, ex["answer"]) for ex in data)
        n_answers = len({ex["answer"] for ex in data})
        assert len(set(boxes.values())) == 1 and len(boxes) % n_answers == 0
        print(f"  {folder}/{name}: {len(data)} questions = {len(boxes) // n_answers} (word, lines) pairs x {n_answers} answers x {next(iter(boxes.values()))}")
    prompts = [{ex["prompt"] for ex in d} for d in files.values()]
    assert not (prompts[0] & prompts[1] or prompts[0] & prompts[2] or prompts[1] & prompts[2])
print("fair questions OK")
print("PASS")
