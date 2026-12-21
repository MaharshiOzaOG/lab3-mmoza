#!/usr/bin/env python3
"""scripts/train_rl.py -- GRPO on the counting task, starting from your SFT checkpoint."""
import argparse, copy, json, random, sys, torch
sys.path.insert(0, ".")
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import reward
from src.training.rl.rollout import rollout
from src.training.rl.logprobs import completion_logprobs
from src.training.rl.grpo import grpo_loss

def evaluate(model, tok, data, n=200):
    hits = 0
    for ex in data[:n]:
        p = tok.encode(ex["prompt"], add_special_tokens=False)
        out = model.generate(torch.tensor([p], device=DEV), 96, do_sample=False)
        hits += reward(tok.decode(out[0, len(p):].tolist()), ex["answer"]) >= 1.0
    return hits / min(n, len(data))

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--config", required=True)
ap.add_argument("--tokenizer", required=True); ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--steps", type=int, default=300); ap.add_argument("--G", type=int, default=8)
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--beta", type=float, default=0.04)
a = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = load_tokenizer(a.tokenizer)
model = TransformerLanguageModel(ModelConfig(**json.load(open(a.config)))).to(DEV)
model.load_state_dict(torch.load(a.ckpt, map_location=DEV)["model_state_dict"])
ref = copy.deepcopy(model).eval().requires_grad_(False)       # frozen anchor
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
train = [json.loads(l) for l in open(f"{a.data}/train.jsonl")]
test = [json.loads(l) for l in open(f"{a.data}/test.jsonl")]
print(f"held-out accuracy before RL: {evaluate(model, tok, test):.3f}")

for step in range(a.steps):
    stats = []
    for ex in random.sample(train, a.batch):
        p = tok.encode(ex["prompt"], add_special_tokens=False)
        seqs, mask = rollout(model, p, G=a.G, eos_id=tok.eos_token_id)              # 1. try
        texts = [tok.decode(s[len(p):][m.bool()].tolist()) for s, m in zip(seqs, mask)]
        r = torch.tensor([reward(t, ex["answer"]) for t in texts], device=DEV)      # 2. grade
        model.eval()                                       # dropout off; gradients still flow
        lp = completion_logprobs(model, seqs, len(p))                               # 3. score
        with torch.no_grad():
            lp_ref = completion_logprobs(ref, seqs, len(p))
        loss, kl = grpo_loss(lp, lp_ref, r, mask, beta=a.beta)                      # 4. compare
        (loss / a.batch).backward()
        stats.append((r.mean().item(), kl.item(), mask.sum(1).mean().item()))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if step % 10 == 0:
        R, KL, L = (sum(s[i] for s in stats) / len(stats) for i in range(3))
        print(f"step {step:4d}  reward {R:.3f}  kl {KL:.4f}  answer length {L:.1f}")
print(f"held-out accuracy after RL:  {evaluate(model, tok, test):.3f}")
torch.save({"model_state_dict": model.state_dict()}, "checkpoints/rl_model.pt")
