import torch
from src.components.feedforward import create_ffn

d, d_ff = 384, 1536
count = lambda m: sum(p.numel() for p in m.parameters())
std = create_ffn("standard", d, d_ff, activation="gelu")
swi = create_ffn("swiglu", d, 2 * d_ff // 3)            # 1024: same budget, 3 matrices instead of 2
print("standard FFN params", count(std), "  SwiGLU params", count(swi))
assert abs(count(std) - count(swi)) / count(std) < 0.01

swi.eval()
x = torch.randn(2, 5, d)
a, g = torch.chunk(swi.linear1(x), 2, dim=-1)
manual = swi.linear2(a * torch.nn.functional.silu(g))
assert torch.allclose(swi(x), manual, atol=1e-6)
print("output shape", tuple(swi(x).shape))
print("PASS")
