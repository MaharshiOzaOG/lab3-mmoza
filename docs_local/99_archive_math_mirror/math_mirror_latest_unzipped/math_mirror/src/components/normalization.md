# `src/components/normalization.py` (325 lines)

Implemented: `LayerNorm`, `RMSNorm`, `PreNorm`, `PostNorm`. Helper `compare_normalizations` (279-325) is a demo, not used.

Why: activations can drift to very different scales layer after layer; normalizing each token vector keeps the scale ~constant so training is stable.

---
## `LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)` (lines 18-103)
### Constructor (46-67)
| line | attribute | shape | role |
|---|---|---|---|
| 53-55 | `normalized_shape`, `eps`, `elementwise_affine` | int, 1e-5, bool | config only |
| 60 | `weight = nn.Parameter(torch.ones(D))` | (D,) | gamma, scale; starts at 1 |
| 64 | `bias = nn.Parameter(torch.zeros(D))` | (D,) | beta, shift; starts at 0 |
Both learned. If `elementwise_affine=False` they are registered as `None`. So at init LayerNorm is a pure standardization (gamma=1, beta=0).

### `forward(x)` x: (B,T,D) (lines 69-98)
```python
mean = torch.mean(x, dim=-1, keepdim=True)                       # 82
var  = torch.var(x, dim=-1, keepdim=True, unbiased=False)        # 87
x_norm = (x - mean) / torch.sqrt(var + self.eps)                 # 91
x_norm = x_norm * self.weight + self.bias                        # 96
```
- `dim=-1` = across the D features of **one token**. Each of the B*T vectors is normalized on its own (no batch statistics, so inference = training behaviour).
- `keepdim=True` keeps shape (B,T,1) so it broadcasts back over D.
- `unbiased=False`: divide by D (not D-1).
- Equation: `y = (x - mu)/sqrt(sigma^2 + eps) * gamma + beta`, mu = mean(x), sigma^2 = mean((x-mu)^2).

Worked example, one token x = [1, 2, 3, 6], D=4:
```
mu = 3.0           var = ((-2)^2+(-1)^2+0+3^2)/4 = 14/4 = 3.5
(x-mu)/sqrt(3.5+1e-5) = [-1.069, -0.535, 0.000, 1.604]    (mean 0, var ~1)
with gamma=[1,1,1,1], beta=0 -> unchanged; gamma=2,beta=1 would give 2*z+1.
```

## `RMSNorm(normalized_shape, eps=1e-6)` (105-174)
Constructor: only `weight = ones(D)` (line 142); no bias.
```python
rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)   # 160
x_norm = x / rms                                                        # 164
x_norm = x_norm * self.weight                                           # 168
```
Equation: `y = x / sqrt(mean(x^2)+eps) * gamma` - no mean subtraction.
Same x = [1,2,3,6]: mean(x^2) = (1+4+9+36)/4 = 12.5, rms = 3.536 -> `[0.283, 0.566, 0.849, 1.697]` (not centered; mean stays positive).

## `PreNorm(dim, fn, norm_type)` / `PostNorm(...)` (177-275)
Constructor: `self.norm` = LayerNorm or RMSNorm (202-205 / 252-255), `self.fn` = the wrapped sub-layer.
- PreNorm forward (225): `x + fn(norm(x))`
- PostNorm forward (275): `norm(x + fn(x))`
**These two wrappers are NOT used by the model.** `TransformerDecoderLayer` writes the same formulas out by hand (`transformer.py:281-298` pre, `:303-318` post). Treat them as reference implementations of those formulas.
Caveat: `fn(self.norm(x), **kwargs)` only works for sub-layers that take one tensor and return one tensor; `MultiHeadAttention` needs (q,k,v,mask) and returns a tuple, so it would not drop in.

---
## Who calls it
- `LayerNorm`: `transformer.py:238, 241` (norm1, norm3 per layer - note there is no norm2 unless cross-attention), `language_model.py:96` (final norm before the output head, applied once after all layers, line 209).
- `RMSNorm`: referenced at `transformer.py:243-246` and `language_model.py:98-99` but those lines assign `None` -> **`norm_type="rmsnorm"` currently crashes**; fix by `RMSNorm(d_model)`.
- Tests/configs use `norm_type: "layernorm"`, `norm_position: "pre"` (see configs/reference/tiny_model_...yaml:18-19).

## Where new functionality slots in
New norm class here -> export in `__init__.py` -> add an `elif norm_type == "..."` branch in `transformer.py:237-248` (3 places) and `language_model.py:94-99` (final norm).

## PLACEHOLDER - optional features
- [ ] RMSNorm wiring in decoder layer + final norm (class itself is done), [ ] QK-norm, [ ] DeepNorm

## PLACEHOLDER - training-path notes
- Identical forward at train time (no running stats, unlike BatchNorm). gamma/beta get gradients; weight decay is usually excluded for them (check training/optimizer thread).
