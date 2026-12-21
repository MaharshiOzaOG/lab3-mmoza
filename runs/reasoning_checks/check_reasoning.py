r"""REASONING checks: SFT masking, the reward, and GRPO learning on a toy task.
run from the project folder:  .venv\Scripts\python.exe runs\reasoning_checks\check_reasoning.py
"""
import sys

import torch

sys.path.insert(0, ".")
from src.data.dataloader import collate_fn
from src.data.sft_dataset import ReasoningSFTDataset
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.training.rl.grpo import grpo_loss
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout

# --- SFT: only the answer is graded ---
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
ds = ReasoningSFTDataset("output/reasoning/test.jsonl", tok)
inp, tgt = ds[0]
graded = tgt[tgt != 0].tolist()
print("graded tokens:", repr(tok.decode(graded)))
assert tok.decode(graded).strip().startswith("<think>")
assert graded[-1] == tok.eos_token_id, "model must learn to stop"
assert inp[0].item() == tok.bos_token_id
print("collated batch shapes:", [tuple(t.shape) for t in collate_fn([ds[0], ds[1], ds[2]])])

# --- reward ---
assert reward("<think> line 1 has 2, total 2. </think> Answer: 2", 2) == 1.1
assert reward("<think> ... </think> Answer: 3", 2) == 0.1
assert reward("Answer: 2", 2) == 0.0

# --- GRPO on a toy: learn to start the answer with token 7, from rewards only ---
torch.manual_seed(0)
cfg = ModelConfig(vocab_size=16, d_model=64, num_layers=2, num_heads=4, d_ff=128, dropout=0.0, max_seq_len=32)
model = TransformerLanguageModel(cfg)
ref = TransformerLanguageModel(cfg)
ref.load_state_dict(model.state_dict())
ref.requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
prompt = [3, 4, 5]


def p7():
    with torch.no_grad():
        return torch.softmax(model(torch.tensor([prompt]))[0][0, -1], -1)[7].item()


print(f"p(first token = 7) before: {p7():.3f}")
seqs, mask = rollout(model, prompt, G=16, max_new_tokens=4, eos_id=2)
loss, kl = grpo_loss(completion_logprobs(model, seqs, 3), completion_logprobs(ref, seqs, 3), torch.zeros(16), mask)
assert abs(loss.item()) < 1e-6 and kl.item() < 1e-6, "equal rewards and same model -> loss 0"
for step in range(40):
    seqs, mask = rollout(model, prompt, G=16, max_new_tokens=4, eos_id=2)
    r = (seqs[:, 3] == 7).float()            # the checker
    model.eval()
    loss, kl = grpo_loss(completion_logprobs(model, seqs, 3), completion_logprobs(ref, seqs, 3).detach(), r, mask)
    loss.backward()
    opt.step()
    opt.zero_grad()
print(f"p(first token = 7) after:  {p7():.3f}")
assert p7() > 0.5
print("PASS")
