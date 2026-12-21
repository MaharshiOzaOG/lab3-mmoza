import torch
from src.components.positional import RotaryPositionalEmbedding
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

torch.manual_seed(0)
d = 64
rope = RotaryPositionalEmbedding(d, max_len=512)
q, k = torch.randn(d), torch.randn(d)

def score(m, n):
    """q placed at position m, k at position n -> rotated dot product"""
    T = max(m, n) + 1
    Q = q.expand(1, 1, T, d).clone(); K = k.expand(1, 1, T, d).clone()
    Qr, Kr = rope(Q, K)
    return (Qr[0, 0, m] @ Kr[0, 0, n]).item()

for m, n in [(5, 2), (105, 102), (300, 297)]:
    print(f"q@{m:3d} . k@{n:3d} = {score(m, n):+.5f}")          # same offset 3 -> same number
assert abs(score(5, 2) - score(105, 102)) < 1e-4 and abs(score(5, 2) - score(300, 297)) < 1e-4
print("different offset:", round(score(5, 1), 5))
Qr, _ = rope(q.view(1, 1, 1, d), k.view(1, 1, 1, d))
assert torch.allclose(Qr.flatten(), q), "position 0 = no rotation"
assert torch.allclose(Qr.norm(), q.norm()), "rotation keeps length"

cfg = ModelConfig(vocab_size=8192, d_model=384, num_layers=6, num_heads=6, d_ff=1536, pos_encoding_type="rope")
logits, _ = TransformerLanguageModel(cfg)(torch.randint(0, 8192, (2, 16)))
print("model with RoPE:", tuple(logits.shape))
print("PASS")
