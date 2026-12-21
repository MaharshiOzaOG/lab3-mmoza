import torch
from src.components.attention import MultiHeadAttention, GroupedQueryAttention, create_causal_mask

torch.manual_seed(0)
d, h = 384, 6
count = lambda m: sum(p.numel() for p in m.parameters())
mha = MultiHeadAttention(d, h, dropout=0.0)
for kv in (6, 3, 2, 1):
    print(f"h_kv={kv}: attention params {count(GroupedQueryAttention(d, h, kv, 0.0)):,}  (MHA {count(mha):,})")

# 1) h_kv == h must be exactly MHA
gqa = GroupedQueryAttention(d, h, h, dropout=0.0)
gqa.load_state_dict(mha.state_dict())
x = torch.randn(2, 10, d); mask = create_causal_mask(10, x.device)
assert torch.allclose(gqa(x, x, x, mask)[0], mha(x, x, x, mask)[0], atol=1e-6)

# 2) with h_kv=2, query heads 0,1,2 share KV head 0 and heads 3,4,5 share KV head 1
g = GroupedQueryAttention(d, h, 2, dropout=0.0)
K = g._repeat_kv(g._split_heads(g.k_proj(x), 2))
assert torch.equal(K[:, 0], K[:, 1]) and torch.equal(K[:, 1], K[:, 2]) and not torch.equal(K[:, 2], K[:, 3])
print("output", tuple(g(x, x, x, mask)[0].shape))
print("PASS")
