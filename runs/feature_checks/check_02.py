import torch
from src.components.normalization import RMSNorm, LayerNorm
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

x = torch.tensor([[2.0, -1.0, 3.0, 0.0]])
y = RMSNorm(4, eps=0.0)(x)
print("RMSNorm([2,-1,3,0]) =", y.tolist()[0])                     # / sqrt(14/4)=1.871
assert torch.allclose(y, x / (14 / 4) ** 0.5)
assert torch.allclose(y.pow(2).mean(-1), torch.ones(1))             # RMS of output = 1
print("mean is NOT removed:", round(y.mean().item(), 3))

def params(norm):
    cfg = ModelConfig(vocab_size=8192, d_model=384, num_layers=6, num_heads=6, d_ff=1536, norm_type=norm)
    return sum(p.numel() for p in TransformerLanguageModel(cfg).parameters())
diff = params("layernorm") - params("rmsnorm")
print("params saved:", diff, "= (2L+1) * d =", 13 * 384)
assert diff == 13 * 384
print("PASS")
