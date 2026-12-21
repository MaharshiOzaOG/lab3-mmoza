import torch
from src.components.feedforward import MixtureOfExperts, DeepSeekMoE, create_ffn
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel

torch.manual_seed(0)
d, d_ff = 384, 1536
count = lambda m: sum(p.numel() for p in m.parameters())
moe = MixtureOfExperts(d, d_ff, num_experts=4, top_k=2, dropout=0.0)
x = torch.randn(4, 64, d)
y = moe(x)
print("basic MoE: out", tuple(y.shape), " aux loss at init", round(moe.aux_loss.item(), 3), "(1.0 = balanced)")
print(f"params: dense FFN {count(create_ffn('standard', d, d_ff)):,}  MoE(4, top-2) {count(moe):,}")
y.sum().backward()
assert moe.gate.weight.grad is not None and moe.gate.weight.grad.abs().sum() > 0, "router must get gradient"

# DeepSeek-style: rig the router so expert 0 grabs every token, then watch the bias fix it (no gradients)
ds = DeepSeekMoE(d, d_ff, num_experts=16, top_k=3, num_shared=1, dropout=0.0, bias_update_speed=0.01)
xs = x + 1.0                                   # inputs share a direction ...
with torch.no_grad():
    ds.gate.weight[0] += 0.05                  # ... that expert 0's router row loves
ds.train()
def load():
    s = torch.sigmoid(ds.gate(xs.reshape(-1, d)))
    idx = torch.topk(s + ds.expert_bias, 3, dim=-1)[1]
    return torch.bincount(idx.flatten(), minlength=16).float()
print("DeepSeek load before:", load().int().tolist())
for _ in range(300):
    with torch.no_grad():
        ds(xs)
print("DeepSeek load after: ", load().int().tolist())
assert load().max() < 2 * load().mean(), "bias should have spread the load"

cfg = ModelConfig(vocab_size=8192, d_model=d, num_layers=2, num_heads=6, d_ff=d_ff, ffn_type="moe", num_experts=4, top_k_experts=2)
m = TransformerLanguageModel(cfg)
m(torch.randint(0, 8192, (2, 16)))
print("aux losses per layer:", [round(l.ffn.aux_loss.item(), 3) for l in m.layers])
print("PASS")
