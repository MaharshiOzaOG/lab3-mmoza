# 04 · The model: `ModelConfig` → `TransformerLanguageModel` → `forward()`

[← 03 Data](03_data_pipeline.md) · **04** · [05 Components →](05_components.md) · [map](README.md#the-map)

> [!TIP]
> **Hardware analogy.** `__init__` is **synthesis**: it instantiates every unit and allocates its weight SRAM.
> `forward()` is the **datapath**: a fixed pipeline of stages (embed → N identical decoder stages → norm → output
> projection), where every stage keeps the same bus width `d_model`. The "residual stream" is that bus; each layer
> *reads* it, computes a correction, and *adds* the correction back on.

---

## 1. The whole forward pass with real shapes

Shapes below are for a batch of **B = 16** stories padded to **T = 200** tokens. Left numbers = the repo
checkpoint (tiny: `d=256, H=4, L=4, d_ff=1024`); right = `configs/small.yaml` (`d=384, H=6, L=6, d_ff=1536`).

```mermaid
flowchart TB
    A["input_ids  (B, T) int64<br/>16 × 200"] --> E["token_embedding<br/>nn.Embedding(8192, d)"]
    E -->|"(B,T,d)  16×200×256"| P["SinusoidalPositionalEncoding<br/>x + pe[:, :T] → dropout"]
    A --> MK["create_causal_mask(T) × create_padding_mask(ids)"]
    MK -->|"mask (B,1,T,T)"| L
    P -->|"(B,T,d)"| L["TransformerDecoderLayer × L<br/>(B,T,d) → (B,T,d)"]
    L -->|"(B,T,d)"| N["final_norm  (LayerNorm d)"]
    N -->|"(B,T,d)"| H["lm_head  Linear(d → 8192)<br/>weight ≡ token_embedding.weight"]
    H -->|"logits (B,T,8192)  16×200×8192"| OUT(["returned: (logits, hidden_states)"])
    style A fill:#fff4dc,stroke:#d99500
    style OUT fill:#fff4dc,stroke:#d99500
    style MK fill:#eaf3fd,stroke:#257de0
```

| Stage | Code | Tensor out | tiny | small | Parameters (tiny) |
|---|---|---|---|---|---:|
| input | `input_ids` | `(B,T)` int64 | 16×200 | 16×200 | — |
| embed | [`x = self.token_embedding(input_ids)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L159 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.token_embedding") | `(B,T,d)` | 16×200×256 | ×384 | 2 097 152 (shared) |
| + position | [`x = self.pos_encoding(x)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L165 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.pos_encoding(x)") | `(B,T,d)` | same | same | 0 (buffer `pe` 512×256) |
| masks | [`causal_mask * padding_mask` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L171-L183 "src/model/language_model.py::TransformerLanguageModel.forward@causal_mask = create..mask = causal_mask *") | `(B,1,T,T)` | 16×1×200×200 | same | 0 |
| N layers | [`x = layer(x, self_attn_mask=mask)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L191-L204 "src/model/language_model.py::TransformerLanguageModel.forward@for layer in self.layers..x = layer(x, self_attn_mask=mask)") | `(B,T,d)` | ×4 | ×6 | 789 760 per layer |
| final norm | [`x = self.final_norm(x)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L208 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.final_norm(x)") | `(B,T,d)` | | | 512 |
| head | [`logits = self.lm_head(x)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L212 "src/model/language_model.py::TransformerLanguageModel.forward@logits = self.lm_head(x)") | `(B,T,V)` | 16×200×8192 | same | 0 (tied) |
| **total** | `get_num_params()` | | | | **5 256 704** (small: 13 793 280) |

> Shapes were **traced with forward hooks** on the real checkpoint (`(2,10)` → `(2,10,256)` → … → `(2,10,8192)`).

![where the parameters live](figures/05_param_breakdown.png)

---

<a id="t_mcfg"></a>
### Box 11 · `ModelConfig`

| | |
|---|---|
| 📍 **Where** | [`src/model/config.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L12-L171 "src/model/config.py::ModelConfig") · [`__post_init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L86-L120 "src/model/config.py::ModelConfig.__post_init__") · [`head_dim` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L122-L125 "src/model/config.py::ModelConfig.head_dim") · [`to_dict` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L127-L150 "src/model/config.py::ModelConfig.to_dict") / [`from_dict` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L152-L155 "src/model/config.py::ModelConfig.from_dict") / [`save` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L157-L162 "src/model/config.py::ModelConfig.save") / [`load` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L164-L171 "src/model/config.py::ModelConfig.load") |
| 📞 **Called by** | `train_model.main` (from yaml), `generate_text.main` (`from_dict` of the checkpoint), `standalone_inference` (`load` of `model_config.json`), tests |
| 🎯 **Purpose** | one object that fully describes the architecture → the model can be rebuilt bit-exact later |
| ⚙️ **Computes** | `__post_init__` checks `d_model % num_heads == 0`, GQA head divisibility, and that every string choice is valid |
| ➡️ **Goes to** | `TransformerLanguageModel(config)` and, via `to_dict()`, into **every checkpoint** |

Presets [`get_small_config` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L175-L196 "src/model/config.py::get_small_config"), [`get_medium_config` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L199-L218 "src/model/config.py::get_medium_config"),
[`get_large_config` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L221-L240 "src/model/config.py::get_large_config"), [`get_experiment_configs` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L244-L268 "src/model/config.py::get_experiment_configs")
are only used as fall-backs (e.g. `generate_text.py` when a checkpoint has no `model_config`) and by tests.

<a id="t_model"></a>
### Box 12 · `TransformerLanguageModel.__init__`: what gets built

| | |
|---|---|
| 📍 **Where** | [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L51-L114 "src/model/language_model.py::TransformerLanguageModel.__init__") |
| 📞 **Called by** | `train_model.main`, `generate_text.main`, `standalone_inference.load_runtime`, `quantization_bonus.create_base_model`, tests |
| ➡️ **Returns** | the module; its `state_dict()` has **69 entries** (67 parameters + the `pe` buffer + `lm_head.weight`, which is the *same tensor* as `token_embedding.weight`) |

```mermaid
flowchart LR
    C["ModelConfig"] --> I["__init__"]
    I --> E["token_embedding<br/>nn.Embedding(V, d, padding_idx=0)"]
    I --> P{"pos_encoding_type"}
    P -->|"sinusoidal ✅"| PS["SinusoidalPositionalEncoding"]
    P -->|"rope / learned"| PN["None  ⛔ TODO"]
    I --> LS["layers = ModuleList(<br/>TransformerDecoderLayer × num_layers)"]
    I --> F{"norm_type"}
    F -->|"layernorm ✅"| FL["final_norm = LayerNorm(d)"]
    F -->|"rmsnorm"| FN["None  ⛔ TODO"]
    I --> H["lm_head = Linear(d, V, bias=False)"]
    H -. "tie_word_embeddings=True:<br/>lm_head.weight = token_embedding.weight" .- E
    I --> W["self.apply(_init_weights)<br/>⚠ every branch is pass"]
```

| Line | Code | Note |
|---|---|---|
| [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L58 "src/model/language_model.py::TransformerLanguageModel.__init__@self.token_embedding = ") | `nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)` | 8192 × 256 table |
| [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L63 "src/model/language_model.py::TransformerLanguageModel.__init__@self.pos_encoding = Sinusoidal") | `SinusoidalPositionalEncoding(d_model, max_len=max_seq_len, dropout)` | 512 × 256 fixed buffer |
| [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L74-L89 "src/model/language_model.py::TransformerLanguageModel.__init__@self.layers = nn.ModuleList(..for _ in range(config.num_layers)") | `nn.ModuleList([TransformerDecoderLayer(...) for _ in range(num_layers)])` | `ModuleList` registers each layer's parameters with the parent |
| [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L104 "src/model/language_model.py::TransformerLanguageModel.__init__@self.lm_head = nn.Linear") | `nn.Linear(d_model, vocab_size, bias=False)` | |
| [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L111 "src/model/language_model.py::TransformerLanguageModel.__init__@self.lm_head.weight = self.token_embedding.weight  #") | `self.lm_head.weight = self.token_embedding.weight` | **weight tying** — one 2 M-parameter matrix used twice |

<a id="init-note"></a>
> [!WARNING]
> **`_init_weights` does nothing** ([↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L116-L133 "src/model/language_model.py::TransformerLanguageModel._init_weights")): every branch is `pass  # STUDENT TODO`.
> So PyTorch defaults are used: `nn.Linear` → uniform ±1/√fan_in (std ≈ 0.036 for 256 inputs), `nn.Embedding` → **N(0, 1)**.
> Because the embedding is tied to `lm_head`, the very first logits have std ≈ √256 = 16 — huge. **Measured** on a fresh
> tiny model: logits std **16.1**, initial loss **≈ 202** instead of the "uniform guess" value ln 8192 ≈ **9.0**.
> Training still converges (it did), but GPT-style init `normal_(std=0.02)` would start much calmer. The trained checkpoint still has embedding std **0.993** — the rows barely moved from their random start
> (see the left panel of the [embedding figure](05_components.md#m_emb)).

---

<a id="m_fwd"></a>
### Box 32 · `forward(input_ids, attention_mask=None, return_hidden_states=False)`

| | |
|---|---|
| 📍 **Where** | [`forward` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L135-L216 "src/model/language_model.py::TransformerLanguageModel.forward") |
| 📞 **Called by** | `Trainer.train_epoch` / `validate` (as `self.model(input_ids, attention_mask=...)`), `TextGenerator._generate_tokens`, `model.generate`, `BeamSearchGenerator`, `quantization_bonus.benchmark_forward`, tests |
| 🎯 **Purpose** | turn token IDs into a next-token score for **every** position |
| ⬅️ **Input** | `input_ids (B,T)`; optional `attention_mask (B,T)` |
| ➡️ **Returns → goes to** | `(logits (B,T,V), hidden_states)` → [loss](07_training_loop.md#s_loss) in training, or [`logits[:, -1, :]`](08_generation.md#g_last) in generation |

```python
x = self.token_embedding(input_ids)                       # (B,T)   -> (B,T,d)
x = self.pos_encoding(x)                                  # + sin/cos position, dropout
causal_mask = create_causal_mask(seq_len, input_ids.device)       # (1,1,T,T)
if attention_mask is not None:
    padding_mask = create_padding_mask(input_ids, self.config.pad_token_id)  # (B,1,1,T)
    mask = causal_mask * padding_mask                     # (B,1,T,T)
else:
    mask = causal_mask
for layer in self.layers:
    x = layer(x, self_attn_mask=mask)                     # (B,T,d) -> (B,T,d)
x = self.final_norm(x)
logits = self.lm_head(x)                                  # (B,T,d) -> (B,T,V)
return logits, hidden_states
```

> [!NOTE]
> The `attention_mask` argument is only used as an **on/off switch**: when it is given, the padding mask is rebuilt
> from `input_ids == pad_token_id`, not from `attention_mask` itself. Same result here (both mark the zeros), but a
> different mask passed in would be ignored. Generation calls `self.model(generated)` **without** a mask → only the
> causal mask is used (fine: a single prompt has no padding).

**`hidden_states`**: with `return_hidden_states=True` the list holds the **input** of each layer
(`hidden_states[0]` = embedding + position). The final layer's output is not appended. Used by the residual-stream figure below.

![residual stream](figures/05_residual_stream.png)

---

<a id="m_final"></a>
### Box 50 · `final_norm`

| | |
|---|---|
| 📍 **Where** | built [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L96 "src/model/language_model.py::TransformerLanguageModel.__init__@self.final_norm = LayerNorm") · used [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L208 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.final_norm(x)") · class [`LayerNorm` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L18-L102 "src/components/normalization.py::LayerNorm") |
| 🎯 **Purpose** | in pre-norm the residual stream is never normalised inside the layers, so its scale drifts; this last norm fixes the scale before the dot-products with the vocabulary |
| ➡️ **Goes to** | `lm_head` |

<a id="m_head"></a>
### Box 51 · `lm_head` (tied to the embedding)

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L212 "src/model/language_model.py::TransformerLanguageModel.forward@logits = self.lm_head(x)") |
| ⚙️ **Computes** | `logits = x @ Wᵀ` with `W = token_embedding.weight (8192 × d)`: a dot product between the final vector and **every** word's embedding row |
| 🧮 **Cost** | one GEMM `(B·T, d) × (d, 8192)` — for the tiny model this is the **single biggest matmul** in the network |
| ➡️ **Goes to** | `logits` |

Intuition for tying: "the vector that *means* 'dog' on the way in" is reused as "the direction that *predicts* 'dog'
on the way out". Saves 2.1 M parameters (40 % of the tiny model).

<a id="m_logits"></a>
### Box 52 · `logits (B, T, 8192)`

`logits[b, t, v]` = un-normalised score that token `v` is `target_ids[b, t]` (= the token after position *t*).
`softmax` over the last dim turns a row into a probability distribution. Where they go next:

| Caller | Uses | Page |
|---|---|---|
| training | all `B·T` rows → cross-entropy against `target_ids` | [07 · loss](07_training_loop.md#s_loss) |
| generation | only the **last** row `logits[:, -1, :]` | [08 · sampling](08_generation.md#g_last) |

---

### Small helpers on the model

| Method | Where | Called by | Computes |
|---|---|---|---|
| `get_num_params(non_embedding=False)` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L298-L311 "src/model/language_model.py::TransformerLanguageModel.get_num_params") | `train_model.main` (print), `generate_text.main`, `standalone_inference.count_parameters`, tests | `sum(p.numel())`; tied weight counted once → 5 256 704 (non-embedding 3 159 552) |
| `estimate_mfu(fwdbwd_per_iter, dt)` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L313-L350 "src/model/language_model.py::TransformerLanguageModel.estimate_mfu") | **nobody** | `6N + 12·L·H·Q·T` FLOPs per token vs a hard-coded 65 TFLOPS (T4). Hardware page: [06](06_hardware_view.md) |
| `generate(...)` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L218-L296 "src/model/language_model.py::TransformerLanguageModel.generate") | `standalone_inference` | [08 · model.generate](08_generation.md#g_mgen) |

**Next:** open each box inside a decoder layer → [05 Components](05_components.md)
