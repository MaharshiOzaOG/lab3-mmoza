# Run from the repo root:  python check_01_init.py
import math, torch, torch.nn.functional as F
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

torch.manual_seed(0)
cfg = ModelConfig(vocab_size=8192, d_model=384, num_layers=6, num_heads=6, d_ff=1536, activation="gelu")
model = TransformerLanguageModel(cfg).eval()
ids = torch.randint(3, cfg.vocab_size, (8, 128))
logits, _ = model(ids)
loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).item()
print(f"loss at init {loss:.3f}   ln(V) = {math.log(cfg.vocab_size):.3f}")
print(f"embedding std {model.token_embedding.weight.std():.4f}   logit std {logits.std():.3f}")
assert abs(loss - math.log(cfg.vocab_size)) < 0.15, "init loss should be ~ln(V): every token equally likely"
print("PASS")
