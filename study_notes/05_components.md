# 05 · Components: every box inside the model

[← 04 Model forward](04_model_forward.md) · **05** · [06 Hardware view →](06_hardware_view.md) · [map](README.md#the-map)

Order on this page = order the data flows through them:
[embedding](#m_emb) → [positional encoding](#m_pos) → [masks](#m_mask) → **decoder layer** ([overview](#l_layer)):
[LayerNorm](#l_norm1) → [multi-head attention](#a_mha) ([projections](#a_proj) → [split](#a_split) → [scaled dot-product](#a_sdpa) → [combine](#a_comb) → [out_proj](#a_out)) →
[residual](#l_res) → [feed-forward](#f_ffn) ([GELU](#f_gelu)) → residual · then [what is *not* implemented](#todo).

All figures come from the **real checkpoint** (`submission/best_model.pt`: tiny, **post-norm**, d = 256, 4 heads, 4 layers).

---

<a id="m_emb"></a>
## Box 33 · `token_embedding`: an 8192 × d lookup table

| | |
|---|---|
| 📍 **Where** | built [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L58 "src/model/language_model.py::TransformerLanguageModel.__init__@self.token_embedding = ") · used [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L159 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.token_embedding") |
| 📞 **Called by** | `TransformerLanguageModel.forward` (first line of real work) |
| ⚙️ **Computes** | `x[b, t, :] = W[input_ids[b, t], :]` — a **gather** (memory read), no arithmetic |
| ➡️ **Returns → goes to** | `(B, T, d)` floats → positional encoding |
| 🔗 **Shared with** | `lm_head` (same tensor) — see [04](04_model_forward.md#m_head) |

> [!TIP]
> **Hardware view.** This is a ROM/SRAM read with the token ID as the address and a 256-wide float word as the data.
> Mathematically it equals `one_hot(id) @ W`, but no one does the matmul. Backward = a scatter-add into the rows that were read.

![embedding similarity](figures/05_embedding_similarity.png)

**How to read this figure — an honest result.** **(A)** The raw rows learned for `' cat'`, `' dog'` … are almost
unrelated (cosine ≈ 0). They are still close to their random **N(0,1)** start, because [`_init_weights` is empty](04_model_forward.md#init-note)
and one epoch of AdamW at lr 3e-4 moves each value by at most ~0.9 against a start of std 1.
**(B)** Read the *same words after all four layers*, at the end of *"Once upon a time there was a ___"*, and clear
structure appears: **nouns** (dog, bird, girl, boy, mom) point one way and **modifiers** (happy, big, little …)
point the opposite way. The layers, not the embedding table, are where this model stores "what kind of word is this
and what should follow it" (after a noun comes a verb or `.`, after an adjective comes a noun).

---

<a id="m_pos"></a>
## Box 34 · `SinusoidalPositionalEncoding`

| | |
|---|---|
| 📍 **Where** | [`class` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L22-L93 "src/components/positional.py::SinusoidalPositionalEncoding") · [`__init__` builds the table ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L44-L76 "src/components/positional.py::SinusoidalPositionalEncoding.__init__") · [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L78-L93 "src/components/positional.py::SinusoidalPositionalEncoding.forward") |
| 📞 **Called by** | `TransformerLanguageModel.forward`, right after the embedding |
| 🎯 **Purpose** | attention by itself is **order-blind** (a set operation); adding a position-dependent vector makes "cat bit dog" ≠ "dog bit cat" |
| ⚙️ **Computes** | `PE[pos, 2i] = sin(pos / 10000^(2i/d))`, `PE[pos, 2i+1] = cos(…)`, precomputed for 512 positions; `forward`: `x + pe[:, :T]`, then dropout |
| ➡️ **Returns → goes to** | `(B, T, d)` → decoder layer 0 |

```python
position = torch.arange(max_len).unsqueeze(1)                                    # (512, 1)
div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # (d/2,)
pe[:, 0::2] = torch.sin(position * div_term)                                     # even dims
pe[:, 1::2] = torch.cos(position * div_term)                                     # odd dims
self.register_buffer("pe", pe.unsqueeze(0))   # saved in state_dict, moved by .to(), NOT trained
...
def forward(self, x):  return self.dropout(x + self.pe[:, :x.size(1)])
```

![positional encoding](figures/06_positional_encoding.png)

Low dimensions oscillate fast (they distinguish neighbours), high dimensions oscillate slowly (they encode coarse
position) — like the bits of a binary counter, but smooth. `register_buffer` is why the `pe` table appears in the
checkpoint (`pos_encoding.pe (1, 512, 256)`) but not in `model.parameters()`.

---

<a id="m_mask"></a>
## Box 35 · `create_causal_mask` × `create_padding_mask`

| | |
|---|---|
| 📍 **Where** | [`create_causal_mask` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L386-L406 "src/components/attention.py::create_causal_mask") · [`create_padding_mask` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L410-L428 "src/components/attention.py::create_padding_mask") · combined in [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L171-L183 "src/model/language_model.py::TransformerLanguageModel.forward@causal_mask = create..mask = causal_mask *") |
| 📞 **Called by** | `TransformerLanguageModel.forward` (once per call); `TransformerDecoderLayer.forward` also builds a causal mask if none is given |
| ⚙️ **Computes** | causal: `torch.tril(ones(T, T))` → `(1,1,T,T)`; padding: `(ids != 0)` → `(B,1,1,T)`; product broadcasts to `(B,1,T,T)` |
| ➡️ **Returns → goes to** | the same `mask` object is passed to **every** layer → `ScaledDotProductAttention` |

![masks](figures/06_masks.png)

> [!TIP]
> **Hardware view.** The mask is a **predicate/valid bit per (query, key) pair**. Instead of skipping work, the code computes
> every score and then forces masked ones to `−inf`, so `softmax` gives them exactly 0 weight. The broadcasting dims
> (the `1`s) mean the `(T,T)` causal mask is stored once and reused for all `B` sequences and all `H` heads.

**Why causal?** Training feeds the whole story at once. Without the mask, position *t* could just *look at* token
*t+1* — which is its own answer. The lower-triangular mask makes the parallel training pass equivalent to *T*
separate "predict the next token from the past only" problems.

---

<a id="l_layer"></a>
## Box 36 · `TransformerDecoderLayer`: one block, two sub-layers

| | |
|---|---|
| 📍 **Where** | [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L196-L250 "src/components/transformer.py::TransformerDecoderLayer.__init__") · [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L252-L320 "src/components/transformer.py::TransformerDecoderLayer.forward") |
| 📞 **Called by** | `TransformerLanguageModel.forward`: `for layer in self.layers: x = layer(x, self_attn_mask=mask)` |
| 🧱 **Owns** | `self_attention` ([MHA](#a_mha)), `ffn` ([PositionWiseFeedForward](#f_ffn) via `create_ffn`), `norm1`, `norm3` ([LayerNorm](#l_norm1)), `dropout` |
| ➡️ **Returns → goes to** | `(B,T,d)` → the next layer, or `final_norm` after the last one |

The two orders the config can select (`norm_position`):

```mermaid
flowchart LR
    subgraph PRE["pre-norm (configs/tiny.yaml, small.yaml)"]
        direction LR
        x0(["x"]) --> n1["norm1"] --> a1["self_attention"] --> d1["dropout"] --> s1(("+"))
        x0 --> s1
        s1 --> n3["norm3"] --> f1["ffn"] --> d2["dropout"] --> s2(("+"))
        s1 --> s2
        s2 --> y0(["x out"])
    end
    subgraph POST["post-norm (tiny_post.yaml = the repo checkpoint)"]
        direction LR
        x1(["x"]) --> a2["self_attention"] --> d3["dropout"] --> s3(("+"))
        x1 --> s3
        s3 --> n4["norm1"] --> f2["ffn"] --> d4["dropout"] --> s4(("+"))
        n4 --> s4
        s4 --> n5["norm3"] --> y1(["x out"])
    end
```

```python
if self.norm_position == "pre":
    normed = self.norm1(x)
    attn_output, _ = self.self_attention(normed, normed, normed, self_attn_mask)
    x = x + self.dropout(attn_output)                 # residual 1
    normed = self.norm3(x)
    ffn_output = self.ffn(normed)
    x = x + self.dropout(ffn_output)                  # residual 2
else:  # post-norm
    attn_output, _ = self.self_attention(x, x, x, self_attn_mask)
    x = self.norm1(x + self.dropout(attn_output))
    ffn_output = self.ffn(x)
    x = self.norm3(x + self.dropout(ffn_output))
```

| | pre-norm | post-norm |
|---|---|---|
| Residual path | a clean "bypass wire" from input to output — gradients flow straight through | every layer re-normalises the bus |
| Scale of `x` | grows with depth → needs `final_norm` | reset to ≈ √d after each layer ([residual figure](04_model_forward.md#m_fwd)) |
| Your report (3 epochs, tiny) | val loss 3.63, ppl 38.2 | val loss **3.52**, ppl **34.2** |
| Usual practice | GPT-2/3, LLaMA, DeepSeek (stable for deep nets) | original 2017 Transformer, BERT |

<a id="l_res"></a>
### Boxes 44 & 49 · the residual adds `x = x + dropout(sublayer(...))`

The sub-layer computes a **correction** Δ that is *added* to the running vector. Hardware analogy: an accumulator
register that every stage reads and adds into, plus a bypass path. Two consequences: the output shape must equal the
input shape (`d` everywhere), and the gradient of `x + Δ(x)` w.r.t. `x` contains an identity term, so deep stacks still train.

---

<a id="l_norm1"></a>
## Boxes 37 & 45 · `LayerNorm` (`norm1`, `norm3`, `final_norm`)

| | |
|---|---|
| 📍 **Where** | [`LayerNorm.__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L46-L67 "src/components/normalization.py::LayerNorm.__init__") · [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L69-L98 "src/components/normalization.py::LayerNorm.forward") |
| 📞 **Called by** | `TransformerDecoderLayer.forward` (2× per layer), `TransformerLanguageModel.forward` (`final_norm`) |
| ⚙️ **Computes** | per token, over its `d` features: subtract mean, divide by √(var + 1e-5), then `× weight + bias` (2·d learned numbers) |
| ➡️ **Returns** | same shape `(B,T,d)` |

```python
mean = torch.mean(x, dim=-1, keepdim=True)
var  = torch.var(x, dim=-1, keepdim=True, unbiased=False)
x_norm = (x - mean) / torch.sqrt(var + self.eps)
x_norm = x_norm * self.weight + self.bias
```

![layernorm and gelu](figures/06_layernorm_gelu.png)

Left: one real token vector entering `layers[0].norm1`, before vs after (mean → 0, std → 1, then the learned affine
reshapes it slightly). **Hardware view:** a two-pass **reduction** over 256 values (mean, then variance) followed by an
element-wise scale — memory-bound, almost no FLOPs, but it needs a cross-lane reduction (warp shuffle on a GPU).

---

<a id="a_mha"></a>
## Box 38 · `MultiHeadAttention.forward`: the token-mixing unit

| | |
|---|---|
| 📍 **Where** | [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L114-L136 "src/components/attention.py::MultiHeadAttention.__init__") · [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L181-L227 "src/components/attention.py::MultiHeadAttention.forward") |
| 📞 **Called by** | `TransformerDecoderLayer.forward` with `(normed, normed, normed, mask)` — query, key and value are all the same tensor = **self**-attention |
| 🎯 **Purpose** | the **only** place where tokens exchange information. Everything else (norm, FFN) works on one token at a time |
| ➡️ **Returns → goes to** | `(output (B,T,d), attention_weights (B,H,T,T))`; the layer keeps the output, drops the weights |

```mermaid
flowchart LR
    X["x (B,T,d)"] --> Q["q_proj"] --> SQ["_split_heads → (B,H,T,hd)"]
    X --> K["k_proj"] --> SK["_split_heads"]
    X --> V["v_proj"] --> SV["_split_heads"]
    SQ --> SD["ScaledDotProductAttention<br/>softmax(QKᵀ/√hd + mask) V"]
    SK --> SD
    SV --> SD
    M["mask (B,1,T,T)"] --> SD
    SD -->|"(B,H,T,hd)"| C["_combine_heads → (B,T,d)"] --> O["out_proj"] --> Y["(B,T,d)"]
```

<a id="a_proj"></a>
### Box 39 · `q_proj`, `k_proj`, `v_proj`: three `nn.Linear(d, d)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L205-L207 "src/components/attention.py::MultiHeadAttention.forward@Q = self.q_proj..V = self.v_proj") — each is one GEMM `(B·T, d) × (d, d)` + bias. Intuition per token:
**Q** = "what am I looking for?", **K** = "what do I contain?", **V** = "what do I hand over if chosen?".

<a id="a_split"></a>
### Box 40 · `_split_heads`: `(B,T,d) → (B,H,T,hd)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L138-L158 "src/components/attention.py::MultiHeadAttention._split_heads") `x.view(B, T, H, hd).transpose(1, 2)` — no arithmetic, no copy:
`view` re-labels the 256 floats as 4 × 64, `transpose` swaps strides so each head becomes a separate "batch" for the next matmul.

<a id="a_sdpa"></a>
### Box 41 · `ScaledDotProductAttention.forward`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L42-L91 "src/components/attention.py::ScaledDotProductAttention.forward") |
| 📞 **Called by** | `MultiHeadAttention.forward` → `self.attention(Q, K, V, mask)` |
| ⚙️ **Computes** | see the five lines below, per batch and per head |
| ➡️ **Returns** | `(output (B,H,T,hd), weights (B,H,T,T))` |

```python
d_k = query.size(-1)                                                    # 64
scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)    # (B,H,T,T)  GEMM #1
scores = scores.masked_fill(mask == 0, float('-inf'))                  # apply predicate bits
attention_weights = F.softmax(scores, dim=-1)                          # each row sums to 1
attention_weights = self.dropout(attention_weights)
output = torch.matmul(attention_weights, value)                        # (B,H,T,hd) GEMM #2
```

*Why ÷√d_k?* A dot product of two 64-dim vectors with unit-variance entries has variance 64; dividing by 8 brings it
back to ~1 so `softmax` is not saturated (saturated softmax ⇒ near-zero gradients).

![attention heads](figures/06_attention_heads.png)

**Reading the real heads (measured on this sentence).**

| Layer · head | avg weight on **itself** | on the **previous** token | on the **first** token | entropy (nats) | Behaviour |
|---|---:|---:|---:|---:|---|
| 0 · 0 | 0.20 | 0.19 | 0.07 | 0.71 | sharp: "me + the word before me" |
| 0 · 1 | 0.29 | 0.15 | 0.08 | 1.16 | sharp, mostly self |
| 0 · 2 | 0.03 | 0.14 | 0.18 | 0.65 | sharp, jumps to specific earlier words; uses `Once` as a parking spot |
| 0 · 3 | 0.10 | 0.12 | 0.27 | 0.74 | sharp, strongest "first-token sink" |
| 3 · 0–3 | ≈ 0.17 | ≈ 0.17 | 0.10–0.16 | ≈ 2.1 | broad average over ~8 past tokens = "gist of the story so far" |

An entropy of 0.7 nats ≈ attending to ~2 tokens; 2.1 nats ≈ ~8 tokens. Every row is a probability distribution over
**earlier** positions only (the upper triangle is exactly 0 because of the causal mask).

<a id="a_comb"></a>
### Box 42 · `_combine_heads`: `(B,H,T,hd) → (B,T,d)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L160-L179 "src/components/attention.py::MultiHeadAttention._combine_heads") `x.transpose(1, 2).contiguous().view(B, T, d)`.
`contiguous()` performs a **real copy** into row-major order (the transposed tensor is strided), because `view`
requires contiguous memory.

<a id="a_out"></a>
### Box 43 · `out_proj`: `nn.Linear(d, d)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L225 "src/components/attention.py::MultiHeadAttention.forward@output = self.out_proj") mixes the 4 heads' 64-dim results back into one 256-dim vector — the heads only talk to each other here.

---

<a id="f_ffn"></a>
## Boxes 46–48 · `PositionWiseFeedForward` (via `create_ffn("standard")`)

| | |
|---|---|
| 📍 **Where** | [`create_ffn` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L305-L342 "src/components/feedforward.py::create_ffn") · [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L45-L65 "src/components/feedforward.py::PositionWiseFeedForward.__init__") · [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L67-L84 "src/components/feedforward.py::PositionWiseFeedForward.forward") |
| 📞 **Called by** | `TransformerDecoderLayer.forward` (`self.ffn(normed)`); built by `create_ffn(ffn_type, d, d_ff, dropout, activation)` in the layer's `__init__` |
| 🎯 **Purpose** | per-token "thinking": the same 2-layer MLP applied independently to every position. Holds **2/3 of each layer's weights** |
| ⚙️ **Computes** | `linear2(dropout(GELU(linear1(x))))` with `d → 4d → d` |
| ➡️ **Returns** | `(B,T,d)` → residual add |

```python
x = self.linear1(x)      # (B,T,256)  -> (B,T,1024)   GEMM
x = self.activation(x)   # GELU, element-wise
x = self.dropout(x)
x = self.linear2(x)      # (B,T,1024) -> (B,T,256)    GEMM
```

<a id="f_gelu"></a>
### Box 47 · `GELU` (chosen by `get_activation("gelu")`)

| | |
|---|---|
| 📍 **Where** | [`GELU.forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/activation.py#L78-L93 "src/components/activation.py::GELU.forward") · factory [`get_activation` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/activation.py#L173-L201 "src/components/activation.py::get_activation") |
| ⚙️ **Computes** | `F.gelu(x, approximate="tanh")` ≈ `0.5·x·(1 + tanh(√(2/π)(x + 0.044715x³)))` |
| 🎯 **Why not ReLU?** | smooth around 0 and lets small negatives through → better gradients; see the right panel of the LayerNorm/GELU figure — most real pre-activations sit in −2…2, exactly where GELU and ReLU differ |

Other activations in [`activation.py`](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/activation.py "src/components/activation.py"): `ReLU`, `SiLU` (= swish), `GLU` — implemented, selectable by
name, not used by the configs.

---

<a id="todo"></a>
## What exists in `src/components` but is **not** wired in / not implemented

| Component | Where | State | What it would change |
|---|---|---|---|
| `GroupedQueryAttention` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L230-L382 "src/components/attention.py::GroupedQueryAttention") | ⛔ `q_proj = None …` — the 3 failing tests | fewer K/V heads → smaller KV cache (LLaMA-2/3, Mistral) |
| `RotaryPositionalEmbedding` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L96-L228 "src/components/positional.py::RotaryPositionalEmbedding") | ⛔ cache / rotate / forward return `None` | rotates Q,K by position instead of adding to x (LLaMA, DeepSeek) |
| `LearnedPositionalEmbedding` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L231-L273 "src/components/positional.py::LearnedPositionalEmbedding") | ⛔ | a trained `nn.Embedding(max_len, d)` (GPT-2) |
| `RMSNorm` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L105-L174 "src/components/normalization.py::RMSNorm") | ✅ class works, ⛔ `norm_type="rmsnorm"` sets `None` in the layer and `final_norm` | cheaper norm without mean/bias (LLaMA, DeepSeek) |
| `PreNorm` / `PostNorm` wrappers | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L177-L225 "src/components/normalization.py::PreNorm") / [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L228-L275 "src/components/normalization.py::PostNorm") | ✅ but unused | the decoder layer inlines the same logic |
| `GLUFeedForward` (glu / swiglu / geglu) | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L87-L163 "src/components/feedforward.py::GLUFeedForward") | ⛔ and `create_ffn` returns `None` | gated FFN (LLaMA's SwiGLU) |
| `MixtureOfExperts` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L166-L301 "src/components/feedforward.py::MixtureOfExperts") | ⛔ | router + many FFN experts (DeepSeek, Mixtral) |
| `TransformerEncoderLayer` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L25-L163 "src/components/transformer.py::TransformerEncoderLayer") | ⛔ | encoder half of encoder-decoder models; not needed for decoder-only |
| cross-attention in the decoder layer | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L286 "src/components/transformer.py::TransformerDecoderLayer.forward@if self.use_cross_attention and encoder_output is not None:") | ⛔ (`use_cross_attention=False` always) | attend to an encoder's output |
| `visualize_*` / `compare_*` helpers | e.g. [`visualize_positional_encoding` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L277-L315 "src/components/positional.py::visualize_positional_encoding"), [`visualize_causal_mask` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L324-L363 "src/components/transformer.py::visualize_causal_mask") | ✅ standalone plotting | not called by the pipeline |

When you implement one of these, ask me to **connect it to the map** — it becomes a new box (see
[README → extending](README.md#extending)).

**Next:** count the FLOPs and bytes of everything above → [06 Hardware view](06_hardware_view.md)
