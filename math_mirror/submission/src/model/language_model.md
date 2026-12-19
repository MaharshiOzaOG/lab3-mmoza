# Math mirror: `submission/src/model/language_model.py`

Line numbers refer to `submission/src/model/language_model.py`. Shipped config: `d=384, H=6 (head_dim 64), L=6, d_ff=1536, V=8192, T_max=512`.
Notation: `B` batch, `T` sequence length, `d` = d_model, `V` = vocab.

Where this file sits in your three-stage picture:

```
tokens (B,T)  ->  [ THIS FILE: forward() ]  ->  logits (B,T,V)
                       ^ built by __init__ (constructor), weights filled from best_model.pt
```

---

## 1. Constructor (`__init__`, lines 51-99): builds the empty machine

Each line creates a bag of numbers (parameters) or a fixed table (buffer). No data flows yet.

| Line | Code | Creates | Shape (shipped) | Count |
|---|---|---|---|---|
| 343 | `self.token_embedding = nn.Embedding(V, d, padding_idx=0)` | lookup table `E`, one row per token | `(8192, 384)` | 3,145,728 |
| 348 | `self.pos_encoding = SinusoidalPositionalEncoding(d, max_len=512, dropout)` | fixed table `PE` (buffer) | `(1, 512, 384)` | 0 trainable |
| 359-375 | `self.layers = ModuleList([TransformerDecoderLayer(...) for _ in range(6)])` | 6 independent blocks (each has its own weights; no sharing) | see `components/transformer.md` | 6 x 1,774,464 |
| 381 | `self.final_norm = LayerNorm(d)` | gamma, beta | `(384,)` each | 768 |
| 389 | `self.lm_head = nn.Linear(d, V, bias=False)` | matrix `W` | `(8192, 384)` (PyTorch stores `out x in`) | 3,145,728 *before tying* |
| 394-396 | `self.lm_head.weight = self.token_embedding.weight` | **throws away** lm_head's own matrix; both names point to the same tensor | same tensor | 0 extra |
| 399 | `self.apply(self._init_weights)` | calls `_init_weights` on every submodule | | |

Total trainable parameters: **13,793,280** (breakdown in `config.md` section 3).

Things to notice, straight from the code:

- Line 342 `padding_idx=0`: row 0 of `E` starts as all zeros, and the lookup of id 0 gets no gradient. (But with tying, row 0 still receives gradient from the `lm_head` side. See section 4.)
- `use_cross_attention=False` (line 372): this is what makes the model **decoder-only**. The decoder layer class has a slot for cross-attention to an encoder; here it is switched off, so there is nothing to attend to except the sequence itself.
- `config.num_kv_heads` and `config.attention_type` are passed down, so config -> model -> layer -> attention is one continuous pipe.
- `_init_weights` (lines 401-418): **both branches are `pass`**. The hints say `normal_(std=0.02)` but the code does nothing, so PyTorch's defaults stay:
  - `nn.Linear`: uniform in `[-1/sqrt(in), +1/sqrt(in)]`, e.g. +-0.051 for in=384.
  - `nn.Embedding`: standard normal N(0,1), so each embedding entry has std 1.
  - `LayerNorm`: gamma=1, beta=0 (set in its own constructor).
  This is not a bug that stops training; it only changes the starting point. With tying, the output matrix also starts at std 1, so initial logits are large (the final-norm output has entries of size about 1, and each logit sums 384 products with N(0,1) numbers, so logits have std about sqrt(384) = 19.6) and the **initial loss is far above ln(8192) = 9.01**. Worth knowing when you read the first training loss.
- Line 399 runs *after* tying, so if you implement init later it touches the shared tensor once for the embedding and once for the linear (same tensor, harmless).

---

## 2. Forward pass (lines 420-501), derived from the code

Walk one batch through it. I use a toy batch first (section 3 shows numbers), then real shapes here.

### Step 0: input (line 439)
`input_ids` shape `(B, T)`, integers in `[0, 8192)`. `batch_size, seq_len = input_ids.shape`.

### Step 1: embedding lookup (line 444)
```python
x = self.token_embedding(input_ids)
```
Math: `x[b,t,:] = E[input_ids[b,t], :]`. It is just "row number id of the table". Equivalent to one-hot(id) @ E, but done by indexing.
Shape: `(B, T) -> (B, T, 384)`. Note: **no multiplication by sqrt(d)** (the original paper does it; this code does not).

### Step 2: add position (lines 448-452)
```python
if self.config.pos_encoding_type in ["sinusoidal", "learned"]:
    x = self.pos_encoding(x)
```
Inside `components/positional.py:91-93`: `x = x + pe[:, :T]` then dropout.
Math: `x'[b,t,:] = x[b,t,:] + PE[t,:]`, where `PE[t,2i] = sin(t / 10000^(2i/d))`, `PE[t,2i+1] = cos(...)`.
The code form is `exp(arange(0,d,2) * -(ln 10000 / d))`, which equals `1/10000^(2i/d)`.
Shape unchanged `(B,T,384)`. The slice `pe[:, :T]` is why **T must be <= 512**: if T = 513 the slice is still 512 long and the add fails with a shape mismatch.

### Step 3: build the mask (lines 456-470)
```python
causal_mask = create_causal_mask(seq_len, device)          # (1,1,T,T) lower triangle of 1s
if attention_mask is not None:
    padding_mask = create_padding_mask(input_ids, pad_id)  # (B,1,1,T): 1 where token != pad
    mask = causal_mask * padding_mask                       # (B,1,T,T)
else:
    mask = causal_mask
```
Math: `mask[b,i,j] = 1` iff `j <= i` AND token `j` is not padding. The 1/0 mask is later turned into `-inf` in the score matrix (`masked_fill(mask == 0, -inf)`), so softmax gives those positions probability exactly 0.
Subtle point: the `attention_mask` argument is only used as an **on/off switch**. The real padding mask is rebuilt from `input_ids == pad_token_id`; the tensor you pass in is never read. The trainer passes it (`trainer.py:123`); `generate()` and the generator do not (so no padding mask at inference, which is fine for single prompts).
Why `(B,1,T,T)`: the `1` in position 2 broadcasts over all 6 heads.

### Step 4: block stack (lines 473-490)
```python
hidden_states = [] if return_hidden_states else None
for layer in self.layers:
    if return_hidden_states: hidden_states.append(x)
    x = layer(x, self_attn_mask=mask)
```
Each pass is one decoder block (pre-norm, the shipped setting):
```
x = x + Dropout(Attn(LayerNorm1(x), mask))
x = x + Dropout(FFN(LayerNorm3(x)))
```
Shape stays `(B,T,384)` through all 6 blocks (that is why the residual `x + ...` is legal). Same `mask` is reused by every layer. Details of attention math are in `components/attention.md` and `components/transformer.md`.
Note `hidden_states` records the **input** to each layer, so it has 6 entries (embedding output, then output of layers 1..5); the output of layer 6 is **not** in it.
The RoPE `if` (481-486) is an empty `pass`: it does nothing today.

### Step 5: final norm (line 494)
```python
x = self.final_norm(x)
```
Math (per position vector `v` of length 384): `y = (v - mean(v)) / sqrt(var(v) + 1e-5) * gamma + beta`. With pre-norm, the residual stream was never normalised after the last block, so this step is required. It is also applied (redundantly) for post-norm.

### Step 6: language-model head (line 499)
```python
logits = self.lm_head(x)
```
Math: `logits[b,t,:] = y[b,t,:] @ E^T` (tied), shape `(B,T,384) @ (384,8192) -> (B,T,8192)`. Entry `logits[b,t,v]` = dot product between the final vector at position t and the embedding of token v: "how much does this position look like token v". No bias.
Return: `(logits, hidden_states)`; **always a tuple**, so callers write `logits, _ = model(x)`.

### Whole forward as one formula
```
x0 = E[ids] + PE[:T]
x_{l+1} = Block_l(x_l, mask)          for l = 0..5
logits = LN(x_6) @ E^T
p(next token | tokens up to t) = softmax(logits[:, t, :])
```

---

## 3. Tiny worked example with real numbers

Toy sizes so you can check by hand: `V=5, d=4, T=3`, ids `[3, 1, 4]`, eval mode (dropout off), pretend there are zero blocks (so you see the skeleton: embed, position, final norm, head).

**Embedding table E (5 x 4)** (made-up numbers):
```
id0 (pad) [ 0.0,  0.0,  0.0,  0.0]
id1       [ 0.1,  0.2,  0.3,  0.4]
id2       [-0.1,  0.0,  0.2,  0.1]
id3       [ 0.5, -0.5,  0.5, -0.5]
id4       [ 1.0,  0.0, -1.0,  0.0]
```
Lookup of `[3,1,4]` = rows 3, 1, 4:
```
[[ 0.5, -0.5,  0.5, -0.5],
 [ 0.1,  0.2,  0.3,  0.4],
 [ 1.0,  0.0, -1.0,  0.0]]
```
**Sinusoidal PE for d=4**: `div_term = exp([0,2] * -(ln(10000)/4)) = [1, 0.01]`. Row t = `[sin(t), cos(t), sin(0.01t), cos(0.01t)]`:
```
t=0 [ 0.0000,  1.0000, 0.0000, 1.0000]
t=1 [ 0.8415,  0.5403, 0.0100, 1.0000]
t=2 [ 0.9093, -0.4161, 0.0200, 0.9998]
```
**x after adding position** (this is what enters the block stack):
```
[[ 0.5000,  0.5000, 0.5000,  0.5000],
 [ 0.9415,  0.7403, 0.3100,  1.4000],
 [ 1.9093, -0.4161, -0.9800, 0.9998]]
```
Notice token `1` at position 1 and token `1` at position 2 would now have *different* vectors. That is the entire purpose of PE: attention itself cannot tell positions apart.

**Mask for ids `[3,1,0]`** (last one is padding) when `attention_mask` is given. Row = query i, column = key j:
```
causal            padding (cols)     product = mask
[1 0 0]           [1 1 0]            [1 0 0]
[1 1 0]    x      [1 1 0]     =      [1 1 0]
[1 1 1]           [1 1 0]            [1 1 0]
```
Row 3 (the pad position) can look at tokens 1 and 2 but nobody can look at it. Without `attention_mask`, only the left matrix is used.

**Final norm of the last row** `v = [1.9093, -0.4161, -0.9800, 0.9998]` (gamma=1, beta=0):
mean = 0.3783; deviations `[1.5311, -0.7944, -1.3583, 0.6216]`; variance = (2.3441+0.6310+1.8448+0.3863)/4 = 1.3016; `sqrt(1.3016 + 1e-5)` = 1.1409.
`y = [1.3420, -0.6963, -1.1905, 0.5448]`.

**Head (tied, `y @ E^T`)**:
```
logit(id0) = 0
logit(id1) = 0.1(1.342)+0.2(-0.696)+0.3(-1.1905)+0.4(0.5448) = -0.144
logit(id2) = -0.1(1.342)+0+0.2(-1.1905)+0.1(0.5448)           = -0.318
logit(id3) = 0.5(1.342)-0.5(-0.696)+0.5(-1.1905)-0.5(0.5448)   =  0.152
logit(id4) = 1.0(1.342)+0-1.0(-1.1905)+0                       =  2.533
```
`softmax([0, -0.144, -0.318, 0.152, 2.533])` is about `[0.061, 0.053, 0.045, 0.071, 0.770]`.
So this toy "model" puts 77% on token 4. A real model gets here after 6 blocks have rewritten `x`. Notice the cause: `y` points in the direction of `E[4]`, because the head is literally a similarity search against the embedding table.

---

## 4. Tying: why `lm_head.weight = token_embedding.weight` works mathematically

- Input side uses row `E[id]` (shape 384).
- Output side uses `E @ y` (all 8192 rows dotted with `y`).
- Both are "token v lives at point `E[v]` in 384-dim space". Reading: the model wants the final vector to land near the embedding of the correct next token.
- Gradient to `E` = (gradient from lookups) + (gradient from head). One tensor, summed gradients.
- Edge case in your config: `padding_idx` zeroes the **lookup** gradient for row 0 only; the head still pushes row 0 (the pad token's logit appears in every softmax denominator while `ignore_index` skips pad *targets*), so row 0 changes during training even though nothing ever "reads" it as an input.

---

## 5. `generate()` (lines 503-581): decode loop (inference path)

Per step, with `generated` of shape `(B, t)`:
```
logits = self(generated)[0][:, -1, :]     # (B, V): only the LAST position matters
logits = logits / temperature
top-k: keep k largest, rest -> -inf        # lines 544-553
softmax -> multinomial   (or argmax if do_sample=False)
generated = cat([generated, next_token])   # (B, t+1)
stop if every row just produced eos (id 2)
```
Math: `p = softmax(z / tau)`. tau < 1 sharpens, tau > 1 flattens. Greedy = `argmax z` (temperature has no effect on argmax). Top-k masks everything below the k-th largest logit with `-inf`, so softmax renormalises over k tokens.
Things the code actually does (so you are not surprised):
- **No KV cache**: each new token re-runs the full forward over all t tokens, so cost grows like t^2 per step.
- **No truncation**: once `t > 512` the PE slice breaks (section 2, step 2). Real use would crop `generated[:, -512:]`.
- **top_p is accepted but ignored** (line 556-559 is `pass`).
- `self.eval()` is called, so dropout is off; `torch.no_grad()` means no graph is stored.
- `standalone_inference.py` decides `do_sample = temperature != 1.0 or top_k or top_p`, so default settings mean greedy.
- `generation/generator.py` has its own, richer loop; it calls `self.model(generated)` (line 128) the same way. That is the one the project uses for strategies.

---

## 6. How weights get from `best_model.pt` into this class

`standalone_inference.py:62-87`, in order:
1. `ModelConfig.load("model_config.json")` -> numbers.
2. `TransformerLanguageModel(model_config)` -> **the constructor above runs**; all parameters get default random init.
3. `checkpoint = torch.load("best_model.pt")` -> dict; takes `checkpoint["model_state_dict"]` (the same key the trainer writes at `trainer.py:227`).
4. `maybe_strip_module_prefix` removes `module.` (added when training used `DataParallel`).
5. `model.load_state_dict(state_dict, strict=True)` -> overwrites every parameter **by name**.

The names come from the attribute names in `__init__`: `token_embedding.weight`, `layers.0.self_attention.q_proj.weight`, ..., `layers.5.norm3.bias`, `final_norm.weight`, `lm_head.weight`, and the buffer `pos_encoding.pe`. `strict=True` means: if you rename `self.final_norm` or change `d_model` or `num_layers`, loading fails with a "missing/unexpected keys" or "size mismatch" error. **Consequence: any architecture change you make requires retraining; the old `best_model.pt` will not fit.** Because of tying, `lm_head.weight` and `token_embedding.weight` are two names for one tensor.

Quick self-check for you (needs torch): `model.state_dict().keys()` lists the exact names; `sum(p.numel() for p in model.parameters())` should print 13,793,280.

---

## 7. Training (loss) notes

- Data gives `input_ids = tokens[:-1]`, `target_ids = tokens[1:]` (`data/dataset.py:141-144`): position t predicts token t+1.
- Trainer (`training/trainer.py:123-127`): `logits, _ = model(input_ids, attention_mask=...)`, then `loss = loss_fn(logits, target_ids)`.
- Loss (`training/loss.py:54-65`): reshape logits to `(B*T, V)`, targets to `(B*T,)`, then `cross_entropy(..., ignore_index=pad_id)`.
  Math: `loss = -(1/N) * sum_{non-pad positions} log softmax(logits)[target]`, `N` = number of non-pad targets.
  Uniform guess gives `ln(8192) = 9.01`; perplexity = `exp(loss)`.
- Gradient flows backwards through: head -> final norm -> 6 blocks -> PE (no params) -> embedding rows that were looked up.
- `model.train()` turns dropout on (PE dropout, attention dropout, residual dropout, FFN dropout); `.eval()` turns it all off. `generate()` forces eval.

## 8. Callers

| File:line | Call | Purpose |
|---|---|---|
| `standalone_inference.py:79-80` | `TransformerLanguageModel(cfg)`, `load_state_dict` | build + load weights |
| `standalone_inference.py:122` | `model.generate(...)` | text from prompt |
| `training/trainer.py:123,126,200` | `self.model(input_ids, attention_mask=...)` | forward for loss |
| `generation/generator.py:128, 322` | `self.model(generated)` / `self.model(seq)` | forward inside decode loops |
| `scripts/train_model.py:206,211-212` | build model, `get_num_params()` | training start |

## 9. Where new things slot in (by position in the forward)

| You want to add | Goes at | Notes |
|---|---|---|
| New position scheme (RoPE) | not step 2. It acts on Q and K **inside attention**, so you pass it through each layer at the `# STUDENT TODO` spot (line 481-486) | needs `head_dim` (64), not `d_model` |
| Different embedding scaling | right after line 444 | e.g. multiply by sqrt(d) |
| Extra input to the stack (e.g. retrieved text embeddings for RAG) | **between step 2 and step 3**, or as extra context tokens in `input_ids` | simplest RAG = put retrieved text into the prompt, no model change |
| KV cache | `forward` (new optional `past_kv` argument) + attention + `generate` | biggest inference speed-up |
| Truncation to `max_seq_len` | top of the `generate` loop, before `self(generated)` | |
| Different head (classification, value head for reasoning/RL) | after step 5 | the final `y` is the thing to hook |
| Final-norm choice | lines 379-384 (constructor) | |
| Weight init | `_init_weights` body | fill the `pass`; retrain from scratch |

## PLACEHOLDER: not implemented yet

- [ ] PLACEHOLDER: **RoPE path**. `pos_encoding = None` (line 351) and the loop `pass` (486). Config accepts "rope" but model does not apply it.
- [ ] PLACEHOLDER: **Learned positions**. Line 353 `None`; forward line 451 would call `None(x)` and crash.
- [ ] PLACEHOLDER: **RMSNorm**. Line 384 `final_norm = None` -> `x = self.final_norm(x)` crashes. Also the per-layer norms are `None` in `transformer.py`.
- [ ] PLACEHOLDER: **GQA** (via `transformer.py`).
- [ ] PLACEHOLDER: **`_init_weights`** (lines 407-418).
- [ ] PLACEHOLDER: **top-p** in `generate` (line 556-559).
- [ ] PLACEHOLDER: **KV cache, context cropping**, `eos` handling per-row (currently one finished row keeps generating until all finish).
- [ ] PLACEHOLDER: **Training notes to expand later**: loss curve, optimizer (AdamW), LR schedule, grad clipping (`trainer.py`, `scheduler.py`). Pointer only for now.
- [ ] PLACEHOLDER: `estimate_mfu` (598-635) is a rough estimate with a hardcoded T4 peak; not math you need.
- [ ] PLACEHOLDER: **RAG hook**, **reasoning/value head** (future, not for now).
