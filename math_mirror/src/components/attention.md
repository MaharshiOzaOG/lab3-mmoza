# `src/components/attention.py` (428 lines)

Implemented (inference path): `ScaledDotProductAttention`, `MultiHeadAttention`, `create_causal_mask`, `create_padding_mask`.
**Stub (not implemented, every line is `None`)**: `GroupedQueryAttention`.

Notation: B batch, T seq_len, D=d_model, H=num_heads, d=head_dim=D/H.

---
## 1. `create_causal_mask(seq_len, device)` (lines 386-406)
```python
mask = torch.tril(torch.ones((seq_len, seq_len), device=device))   # line 401
mask = mask.view(1, 1, seq_len, seq_len)                            # line 404
```
`ones(T,T)` is a T x T matrix of 1s. `tril` zeroes everything above the diagonal. `view(1,1,T,T)` only adds two size-1 axes so it broadcasts over B and H.

T=3:
```
M = [[1 0 0]
     [1 1 0]
     [1 1 1]]       M[i][j]=1 means "query i may look at key j"  (j <= i)
```
Reading the code you can already see the rule: row i has ones in columns 0..i, so token i sees only itself and the past.

## 2. `create_padding_mask(seq, pad_idx=0)` (lines 410-428)
```python
mask = (seq != pad_idx).int()                      # line 423: 1 for real token, 0 for pad
mask = mask.view(seq.size(0), 1, 1, seq.size(1))   # line 426: (B,1,1,T)
```
Example ids `[5, 9, 0, 0]` -> `[1,1,0,0]`. Shape (B,1,1,T) broadcasts down the query axis, i.e. it blanks out **columns** (keys) that are padding.
Combined later by multiplication in `language_model.py:183`: `causal * padding` -> a cell is 1 only if both say 1 (logical AND). Note: with `pad_token_id`, any real token that equals the pad id would also be masked.

---
## 3. `ScaledDotProductAttention` (lines 21-91)
### Constructor (lines 38-40)
| attribute | what | shape / value |
|---|---|---|
| `self.dropout` | `nn.Dropout(p)`; zeroes entries randomly in training, identity in `eval()` | no weights |

No learnable weights at all. Everything is a fixed formula.

### `forward(query, key, value, mask)` - the core equation
Inputs are already split into heads: Q,K,V are (B,H,T,d).
```python
d_k = query.size(-1)                                                  # 67 -> d
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k) # 72
scores = scores.masked_fill(mask == 0, float('-inf'))                 # 78
attention_weights = F.softmax(scores, dim=-1)                         # 82
attention_weights = self.dropout(attention_weights)                   # 85
output = torch.matmul(attention_weights, value)                       # 89
```
Line by line:
1. `key.transpose(-2,-1)`: (B,H,T,d) -> (B,H,d,T). `matmul` of (T,d) x (d,T) = (T,T): entry (i,j) = sum_k Q[i,k]*K[j,k] = dot(q_i, k_j). So `scores = Q K^T / sqrt(d)`.
2. Why `/sqrt(d)`: a dot product of d random unit-variance numbers has variance d; dividing keeps variance ~1 so softmax does not saturate.
3. `masked_fill(mask==0, -inf)`: wherever the mask is 0, score becomes -inf. `exp(-inf)=0`, so after softmax that cell has weight exactly 0.
4. `softmax(dim=-1)`: along the last axis = across keys j for each query i: `A[i,j] = exp(s_ij) / sum_j' exp(s_ij')`. Every **row** sums to 1.
5. `A @ V`: row i of output = sum_j A[i,j] * v_j -> a weighted average of value vectors.

Equation: `Attention(Q,K,V) = softmax( mask( Q K^T / sqrt(d) ) ) V`

### Worked example (T=3, d=2, one head, causal mask)
```
Q = K = [[1,0],[0,1],[1,1]]      V = [[1,2],[3,4],[5,6]]
Q K^T = [[1 0 1]                 /sqrt(2) -> S = [[.707  0    .707]
         [0 1 1]                                  [0    .707 .707]
         [1 1 2]]                                 [.707  .707 1.414]]
mask (tril) -> -inf above diagonal:
         [[.707 -inf -inf]
          [0    .707 -inf]
          [.707 .707 1.414]]
softmax per row:
A = [[1     0     0   ]      row0: only itself -> weight 1
     [.330  .670  0   ]      row1: e^0=1, e^.707=2.03 -> 1/3.03, 2.03/3.03
     [.248  .248  .503]]     row2: e^.707,e^.707,e^1.414 = 2.03,2.03,4.11 over 8.17
Output = A V = [[1.00 2.00]
                [2.34 3.34]      = .33*[1,2] + .67*[3,4]
                [3.51 4.51]]
```
Token 0's output is exactly v_0: with a causal mask the first token can only copy itself.

---
## 4. `MultiHeadAttention` (lines 94-227)
### Constructor (lines 114-136)
| line | attribute | what | shape |
|---|---|---|---|
| 118-120 | `d_model`, `num_heads`, `head_dim = D//H` | `assert D % H == 0` so heads tile D exactly | ints |
| 125 | `q_proj = nn.Linear(D, D)` | `Q = x W_q^T + b_q` | W_q (D,D), b (D) |
| 126 | `k_proj = nn.Linear(D, D)` | same for K | (D,D)+(D) |
| 127 | `v_proj = nn.Linear(D, D)` | same for V | (D,D)+(D) |
| 131 | `out_proj = nn.Linear(D, D)` | mixes concatenated heads back | (D,D)+(D) |
| 134 | `attention = ScaledDotProductAttention(dropout)` | the section-3 module (reused, no extra weights) | - |
| 136 | `dropout` | **created but never used** in `forward` (dropout happens inside `self.attention` only) | - |

Params per layer: 4*(D*D + D) = 4D^2 + 4D. For D=256: 263,168.

### `_split_heads` (lines 138-158)
```python
x = x.view(B, T, H, d)     # 152: cut the D axis into H chunks of size d
x = x.transpose(1, 2)      # 156: (B,T,H,d) -> (B,H,T,d)
```
No arithmetic. Head h owns feature columns `[h*d, (h+1)*d)`. Example D=4,H=2,d=2: a token vector `[a,b,c,d]` -> head0 = `[a,b]`, head1 = `[c,d]`.

### `_combine_heads` (lines 160-179) - exact inverse
`transpose(1,2)` -> (B,T,H,d); `contiguous().view(B,T,D)` -> concatenate heads side by side: `[head0 | head1 | ...]`. (`contiguous()` is needed because transpose leaves memory non-contiguous and `view` requires it.)

### `forward(query, key, value, mask)` (lines 181-227)
```python
Q = self.q_proj(query); K = self.k_proj(key); V = self.v_proj(value)   # 205-207
Q,K,V = split_heads(...)                                                 # 211-213
attn_output, attention_weights = self.attention(Q, K, V, mask)          # 217
attn_output = self._combine_heads(attn_output)                           # 221
output = self.out_proj(attn_output)                                      # 225
```
Math: `Q = X W_q + b_q` (B,T,D) ; split -> H independent (T,d) problems; each does section 3; concat; `out = concat(head_1..head_H) W_o + b_o`.
Self-attention = caller passes the **same tensor** three times (`transformer.py:282` passes `normed, normed, normed`), so Q,K,V come from the same x but through three different weight matrices.
Returns `(output (B,T,D), weights (B,H,T,T))`; the decoder layer discards the weights (`attn_output, _`).

Tiny numeric: D=4,H=2, x one token `[1,0,2,1]`, if W_q = identity then Q=x, heads `[1,0]` and `[2,1]` attend independently; then `out_proj` mixes all 4 numbers into 4 new ones.

---
## 5. `GroupedQueryAttention` (lines 230-382) - STUB
Constructor sets the ints (264-268: `num_kv_heads`, `num_queries_per_kv = H // num_kv_heads`) but all layers (`q_proj`, `k_proj`, `v_proj`, `out_proj`), `_repeat_kv` and `forward` are `None`/unfinished.
Math it would implement: K,V have `Hkv < H` heads (projection `D -> Hkv*d`); each KV head is copied `H/Hkv` times (`repeat_interleave`) so shapes match, then section 3 as usual. Saves KV-cache memory.
Hit by `transformer.py:221` if `attention_type="gqa"` -> currently sets `None` and would crash at forward.

---
## Who calls what
| function | called from |
|---|---|
| `create_causal_mask` | `language_model.py:171`; also `transformer.py:275` (fallback if `self_attn_mask is None`) |
| `create_padding_mask` | `language_model.py:178` (only when `attention_mask` given) |
| `MultiHeadAttention` | built `transformer.py:217`; called `transformer.py:282` (pre-norm) / `:303` (post-norm) |
| `ScaledDotProductAttention` | built `attention.py:134` |

## Where new functionality slots in
- **KV cache (fast generation)**: inside `MultiHeadAttention.forward`, between lines 211-213 (after split) and 217 (before attention): concatenate cached K,V (B,H,T_past,d) with the new K,V along dim 2; Q stays length 1. Mask must then be (1,1,1,T_total). Not present today: generation recomputes the whole prefix each step.
- **RoPE**: also between 213 and 217: rotate Q and K (not V) per position, then attend.
- **Flash / SDPA kernel**: replace lines 72-89 in `ScaledDotProductAttention.forward`.
- **Sliding window / other masks**: new function next to `create_causal_mask`; combine by multiplication in `language_model.py:183`.

## PLACEHOLDER - optional features not implemented
- [ ] GQA / MQA (stub above)
- [ ] RoPE hook, KV cache, flash attention, cross-attention mask path

## PLACEHOLDER - training-path notes
- Same forward; `dropout` active (`model.train()`); full-length mask each step; loss in `training/` (to be filled by training thread). Backward flows through `softmax`, `matmul`, and the four Linear layers.
