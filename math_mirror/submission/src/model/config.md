# Math mirror: `submission/src/model/config.py`

`ModelConfig` is a plain dataclass: a labelled bag of numbers. It does **no math itself**, but every number in it decides a tensor shape in `language_model.py`. This file tells you which number becomes which shape.

Line numbers refer to `submission/src/model/config.py`.

## 1. The field list, and what each one controls

Values shown: the shipped model, from `submission/model_config.json`.

| Field (line) | Shipped | Where it is used | Shape / effect |
|---|---|---|---|
| `vocab_size` (72) | 8192 | `nn.Embedding`, `lm_head` | rows of embedding table `(V, d)`; width of logits `(B,T,V)` |
| `d_model` (73) | 384 | everywhere | width of every hidden vector `x[b,t,:]` |
| `max_seq_len` (74) | 512 | sinusoidal table | rows of the `pe` table `(1, 512, d)`; the longest input the model can take |
| `num_layers` (77) | 6 | `ModuleList` | how many decoder blocks are stacked |
| `num_heads` (78) | 6 | attention | splits `d` into 6 heads |
| `d_ff` (79) | 1536 | FFN | hidden width inside the FFN: `d -> 1536 -> d` |
| `dropout` (80) | 0.1 | PE, attention, FFN, residuals | randomly zeroes 10% in training; **off in `.eval()`** |
| `attention_type` (83) | "mha" | decoder layer | "mha" works; "gqa" currently crashes (see PLACEHOLDERS) |
| `num_kv_heads` (84) | null | GQA only | ignored for mha |
| `pos_encoding_type` (85) | "sinusoidal" | model `__init__` | only "sinusoidal" works end to end |
| `norm_type` (86) | "layernorm" | blocks + final norm | "rmsnorm" currently crashes |
| `norm_position` (87) | "pre" | decoder layer | pre-norm vs post-norm wiring |
| `ffn_type` (88) | "standard" | `create_ffn` | which FFN class |
| `activation` (89) | "gelu" | FFN | the nonlinearity |
| `num_experts`, `top_k_experts` (92-93) | 8, 2 | MoE only | unused for "standard" |
| `pad_token_id` (96) | 0 | embedding `padding_idx`, padding mask, loss `ignore_index` | token id 0 means "empty" |
| `bos_token_id` (97) | 1 | not read inside `model/` | tokenizer adds it |
| `eos_token_id` (98) | 2 | `generate()` stop test | stop when every sequence emits id 2 |
| `tie_word_embeddings` (101) | true | `lm_head.weight = token_embedding.weight` | output matrix **is** the input embedding matrix, transposed in use |

## 2. Derived numbers (read straight from the code)

- `head_dim` (property, line 139-142): `d_model // num_heads` = 384 // 6 = **64**. Each head works on a 64-wide slice.
- `__post_init__` (103-137) is the guard rail. It runs automatically right after the dataclass sets the fields:
  - `d_model % num_heads != 0` -> error. 384 % 6 = 0, fine. Reason: `view(B, T, H, d/H)` in attention needs exact division.
  - `attention_type == "gqa"` and `num_kv_heads is None` -> sets it to `num_heads // 2`. It **mutates the config**, so `to_dict()` after construction shows the filled-in value.
  - Then it checks each string is in an allowed list. Note it does not check `activation`.
  - Example failure: `ModelConfig(d_model=100, num_heads=8)` -> `100 % 8 = 4` -> `ValueError`.

## 3. Parameter count of the shipped config (hand-derived, verify with `get_num_params()`)

I could not run PyTorch in this environment (not installed), so these are computed by hand from the layer definitions. d=384, V=8192, d_ff=1536, L=6.

| Piece | Formula | Count |
|---|---|---|
| Token embedding `(V,d)` | 8192 x 384 | 3,145,728 |
| Per layer: attention q,k,v,out (each `d x d` + bias `d`) | 4 x (384x384 + 384) | 591,360 |
| Per layer: FFN `linear1` `d x d_ff + d_ff` | 384x1536 + 1536 | 589,824 + 1,536 = 591,360 |
| Per layer: FFN `linear2` `d_ff x d + d` | 1536x384 + 384 | 590,208 |
| Per layer: 2 LayerNorms (gamma+beta, `2d` each) | 2 x 768 | 1,536 |
| **One layer total** | | **1,774,464** |
| 6 layers | 6 x 1,774,464 | 10,646,784 |
| Final LayerNorm | 2 x 384 | 768 |
| `lm_head` | tied, **0 extra** (shares the embedding tensor) | 0 |
| **Total** | 3,145,728 + 10,646,784 + 768 | **13,793,280** (~13.8M) |
| `pe` buffer `(1,512,384)` | 196,608 numbers, **not a parameter** (not trained, not counted) | - |

`get_num_params(non_embedding=True)` (language_model.py:583-596) subtracts the 3,145,728 embedding numbers -> 10,647,552.

Why tying matters for the count: untied, `lm_head` would add another 3,145,728. Tying also means the 8192 x 384 table is trained by **two** gradient sources (input lookup, output projection).

How params scale (useful for your "go bigger" plan): per layer is about `12 d^2` (4d^2 attention + 8d^2 for FFN when d_ff = 4d). Doubling d_model roughly quadruples non-embedding parameters.

## 4. Presets (lines 192-257), side by side

| | small (192) | medium (216) | large (238) | shipped json |
|---|---|---|---|---|
| vocab | 8000 | 16000 | 32000 | 8192 |
| d_model | 256 | 512 | 768 | 384 |
| layers | 4 | 6 | 12 | 6 |
| heads | 4 | 8 | 12 | 6 |
| d_ff | 1024 | 2048 | 3072 | 1536 |
| attention | mha | gqa(4) | gqa(4) | mha |
| pos enc | sinusoidal | rope | rope | sinusoidal |
| norm | layernorm | rmsnorm | rmsnorm | layernorm |
| ffn | standard | swiglu | swiglu | standard |

`get_medium_config()` and `get_large_config()` use gqa/rope/rmsnorm/swiglu. **Those paths contain unfinished stubs, so constructing a model from them fails today** (section 6).

`get_experiment_configs()` (261-285) builds variants with the trick `ModelConfig(**{**base.to_dict(), "norm_type": "rmsnorm"})`: dump to dict, override one key, rebuild. Rebuilding re-runs `__post_init__`, so each variant is re-validated.

## 5. Save / load (the bridge to inference)

- `to_dict()` (144-167): config -> dict. **Must list every field**; a field missing here is silently not saved.
- `save(path)` (174-179): `json.dump(to_dict())`. This produced `submission/model_config.json`.
- `load(path)` (181-188): `json.load` -> `from_dict` -> `cls(**dict)`. Called at `standalone_inference.py:66`.
- Round trip is exact for the shipped file. Loading an old JSON missing a new field is fine (defaults fill in); a JSON with an **unknown** key crashes (`cls(**dict)` TypeError).

The config does **not** hold weights. The weights live in `best_model.pt`, and the config only tells the code what empty shapes to build before the weights are poured in (see `language_model.md`, section 6).

## 6. Callers

| File:line | Use |
|---|---|
| `submission/standalone_inference.py:66` | `ModelConfig.load("model_config.json")` |
| `scripts/train_model.py:185-204` | builds `ModelConfig` from YAML + tokenizer; note `tie_word_embeddings` is not passed, so it stays `True` |
| `language_model.py:51` | `__init__(self, config)` reads fields as `config.xxx` |
| `generator.py:405-407` | test only: `get_small_config()`, then overrides `vocab_size` |

## 7. Where new things slot in

New knob checklist (all four, or it breaks silently):
1. field with default in the dataclass (after line 101),
2. entry in `to_dict()`,
3. check in `__post_init__` if it has a limited set of values,
4. read it in `language_model.py` / `components`.

## PLACEHOLDER: not implemented yet

- [ ] PLACEHOLDER (GQA): `attention_type="gqa"`. Config side is done; `components/transformer.py` sets `self.self_attention = None  # STUDENT TODO`.
- [ ] PLACEHOLDER (RoPE / learned positions): config validates them but `language_model.py` sets `self.pos_encoding = None`.
- [ ] PLACEHOLDER (RMSNorm): `language_model.py` sets `self.final_norm = None` for rmsnorm; `transformer.py` sets norms to `None`.
- [ ] PLACEHOLDER (MoE/GLU): fields exist (`num_experts`, `top_k_experts`).
- [ ] PLACEHOLDER (validation): no check on `activation`, on `max_seq_len > 0`, or on `top_k_experts <= num_experts`.
- [ ] PLACEHOLDER (training config): learning rate etc. live in YAML under `configs/`, not here.
- [ ] PLACEHOLDER (future scale-up): `n_kv_heads`, `rope_base`, `rope_scaling`, `vocab` of a real tokenizer.
