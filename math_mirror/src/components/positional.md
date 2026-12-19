# `src/components/positional.py` (315 lines)

Implemented: `SinusoidalPositionalEncoding`. **Stubs** (all `None`): `RotaryPositionalEmbedding`, `LearnedPositionalEmbedding`.
`visualize_positional_encoding` (277-315) is a plotting helper, not part of the model.

Why it exists: attention (`attention.md`) treats the input as a set; swapping two tokens just swaps two rows of the output. Adding a position-dependent vector to each token embedding is what gives order.

---
## `SinusoidalPositionalEncoding(d_model, max_len=5000, dropout=0.1)` (lines 22-93)
### Constructor, line by line (lines 44-76)
```python
pe = torch.zeros(max_len, d_model)                                           # 50
position = torch.arange(max_len).unsqueeze(1)                                # 54
div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # 60
pe[:, 0::2] = torch.sin(position * div_term)                                 # 65
pe[:, 1::2] = torch.cos(position * div_term)                                 # 70
pe = pe.unsqueeze(0)                                                         # 73
self.register_buffer("pe", pe)                                               # 76
```
| line | tensor | shape | meaning |
|---|---|---|---|
| 50 | `pe` | (L, D) (L=max_len) | empty table, one row per position |
| 54 | `position` | (L, 1) | column `[0,1,2,...]`; `unsqueeze(1)` so it can broadcast against a row |
| 60 | `div_term` | (D/2,) | `exp(-2i * ln(10000)/D)` for i=0..D/2-1. Since `exp(-a*ln b) = b^-a`, this is **`1 / 10000^(2i/D)`** - a frequency that shrinks geometrically |
| 65 | even columns `0::2` | (L, D/2) | `sin(pos * freq_i)` |
| 70 | odd columns `1::2` | (L, D/2) | `cos(pos * freq_i)` |
| 73 | `pe` | (1, L, D) | leading 1 = batch axis |
| 76 | buffer | | saved in `state_dict`/moved with `.to(device)` but **not trained** (no gradient) |

So `PE[pos, 2i] = sin(pos / 10000^(2i/D))`, `PE[pos, 2i+1] = cos(pos / 10000^(2i/D))`.
`position * div_term` is (L,1)*(D/2,) -> (L,D/2): an outer product, entry (p,i) = p * freq_i.

### Worked example: D=4, positions 0..3
`div_term = exp([0,2] * -(ln 10000 / 4)) = [1, 0.01]` (fast pair, slow pair)
```
pos  [sin(p*1)  cos(p*1)  sin(p*.01)  cos(p*.01)]
0    [ 0.000     1.000     0.000       1.000 ]
1    [ 0.841     0.540     0.010       1.000 ]
2    [ 0.909    -0.416     0.020       1.000 ]
3    [ 0.141    -0.990     0.030       1.000 ]
```
Columns 0-1 oscillate quickly (period 2pi), columns 2-3 barely move: like the digits of a clock - fast hand and slow hand. Each position gets a unique fingerprint. Rows are fixed numbers, nothing to learn.

### `forward(x)` (lines 78-93)
```python
x = x + self.pe[:, :x.size(1)]    # 91
return self.dropout(x)            # 93
```
`x` is (B,T,D) token embeddings. `pe[:, :T]` is (1,T,D); broadcasting adds the same position rows to every batch item: `x'[b,t,:] = x[b,t,:] + PE[t,:]`. Then dropout (identity in eval).
Numeric: embedding of token at pos 1 = `[0.5, -1, 2, 0]` -> `[1.341, -0.460, 2.010, 1.000]`.
Constraint: T must be <= max_len (here `config.max_seq_len`), otherwise the slice is shorter and the add fails.
Note: there is **no multiplication by sqrt(D)** on the embedding (the original paper does that); `language_model.py:159 -> 166` goes straight embedding -> add PE. Embedding init std 0.02 is small relative to PE values in [-1,1], so position can dominate early in training.

---
## `RotaryPositionalEmbedding` (96-228) - STUB
Constructor sets `dim, max_len, base` (123-125); `inv_freq`, `t`, `freqs`, `emb`, `_rotate_half`, and `forward` are `None`.
Math it will implement: for each pair of features (x_{2i}, x_{2i+1}) of q and k, rotate by angle `m * theta_i` (m=position, `theta_i = base^(-2i/d)`):
`[x'_{2i}, x'_{2i+1}] = [x_{2i} cos - x_{2i+1} sin, x_{2i} sin + x_{2i+1} cos]`. Applied to Q and K only (not added to embeddings), so `q_m . k_n` depends only on m-n.
Mirrors the same `inv_freq = 1/base^(2i/d)` as `div_term` above.

## `LearnedPositionalEmbedding` (231-273) - STUB
Would be `nn.Embedding(max_len, D)` looked up with `arange(T)` and added: `x + E[0:T]`. `E` is trained.

---
## Who calls it
- Built: `language_model.py:62-63` if `config.pos_encoding_type == "sinusoidal"` (the tiny/small configs use this). `"rope"` / `"learned"` branches at lines 64-68 set `None` (crash later).
- Called: `language_model.py:166` `x = self.pos_encoding(x)` right after `token_embedding` (line 159) and before the layer loop (line 191).

## Where new functionality slots in
- Learned PE: fill the stub; `language_model.py:68` already routes to it, and line 163 already adds it like sinusoidal.
- RoPE: **cannot** go at line 166 (it acts on Q,K, not x). It must be called inside `MultiHeadAttention.forward` between split_heads and attention (`attention.md`), so `language_model.py:196-200` (the `pass` block) and the layer constructor need a way to hand it down.
- Longer context than `max_seq_len`: sinusoidal formula works for any pos; only the cached table limits it.

## PLACEHOLDER - optional features
- [ ] RoPE, [ ] learned PE, [ ] ALiBi / scaling of context

## PLACEHOLDER - training-path notes
- Same module; dropout (0.1) active in training. Buffer is saved in checkpoints (harmless).
