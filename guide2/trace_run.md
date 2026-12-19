# Guide 2, Phase B: the run (prompt → generated text)

Machine-readable trace for the Guide 2 assembler. Every stop was checked against
`submission/src` (byte-identical to the root `src/`) at commit `94d8221`, and the
behaviours marked **[ran]** were executed on CPU (torch 2.16, tokenizers 0.22.2, the tokenizers version pinned in
`experiments_3ep/metadata/requirements_freeze.txt`; the original run used torch 2.6.0+cu124).

All paths below are relative to `submission/`. `SI` = `standalone_inference.py`,
`LM` = `src/model/language_model.py`, `TR` = `src/components/transformer.py`,
`AT` = `src/components/attention.py`, `PE` = `src/components/positional.py`,
`NO` = `src/components/normalization.py`, `FF` = `src/components/feedforward.py`,
`AC` = `src/components/activation.py`, `BB` = `src/tokenizer/byte_bpe.py`,
`BA` = `src/tokenizer/base.py`.

## Symbols used for shapes

| Symbol | Meaning | Value | Comes from (`model_config.json`) |
|---|---|---|---|
| B | batch | 1 | `SI:115` wraps one prompt in a list |
| T | current sequence length | 7 on loop step 1 for the sample prompt, +1 every step | prompt length + tokens generated so far |
| d | model width | 384 | `d_model` |
| h | heads | 6 | `num_heads` |
| d_h | head width | 64 | `d_model // num_heads` (`AT:120`) |
| d_ff | FFN hidden width | 1536 | `d_ff` |
| V | vocabulary | 8192 | `vocab_size` |
| L | layers | 6 | `num_layers` |
| T_max | longest sequence the PE table covers | 512 | `max_seq_len` |

Sample prompt used throughout: `"Once upon a time,"` (the one in `lab3_submission_check/submission/output.json`).

---

## 0. Before the run starts: what Phase A left on the table

When `main()` reaches `SI:172`, `load_runtime()` (`SI:60-96`, called at `SI:170`) has already returned
`runtime = {"model", "tokenizer", "device", "dtype", "artifact_paths", "submission_name"}`.
Every `self.xxx` used in the run below was created in one of two constructor chains:

**Chain 1, tokenizer** — `SI:65 load_tokenizer()` → `src/tokenizer/loading.py:29-41` →
`detect_tokenizer_type()` returns `"byte_bpe"` (model.type == "BPE" and pre_tokenizer.type == "ByteLevel" in `tokenizer.json`) →
`ByteLevelBPETokenizer()` (`BB:25-29`) → `.load()` (`BB:121-123`) → `Tokenizer.from_file` + `_sync_from_tokenizer()` (`BB:46-60`).

**Chain 2, model** — `SI:79 TransformerLanguageModel(model_config)` → `LM:51-114`. Then `SI:80 load_state_dict(strict=True)`
overwrites every weight (and the `pos_encoding.pe` buffer, which is in the state dict), `SI:81 .to(device)`, `SI:82 .eval()`.

### Master "already built" table (referenced by every stop)

| Attribute | Built at | Constructor call | Config fields → value | Resulting tensor(s) |
|---|---|---|---|---|
| `model.config` | `LM:53` | stores the `ModelConfig` | whole file | read at run time for `pos_encoding_type`, `pad_token_id`, `eos_token_id` |
| `model.token_embedding` | `LM:58` | `nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)` | 8192, 384, 0 | `weight` (8192, 384) |
| `model.pos_encoding` | `LM:63` | `SinusoidalPositionalEncoding(d_model, max_len=max_seq_len, dropout)` → `PE:44-76` | 384, 512, 0.1 | buffer `pe` (1, 512, 384); `dropout` p=0.1 |
| `model.layers` | `LM:74-90` | `nn.ModuleList([TransformerDecoderLayer(...) for _ in range(num_layers)])` | `num_layers`=6 | 6 independent layers |
| `layers[i].norm_position` | `TR:212` | stored string | `norm_position`="pre" | picks the pre-norm branch at `TR:277` |
| `layers[i].use_cross_attention` | `TR:213` | stored bool | hard-coded `False` at `LM:87` | cross-attn branch skipped |
| `layers[i].self_attention` | `TR:217` | `MultiHeadAttention(d_model, num_heads, dropout)` → `AT:114-136` | `attention_type`="mha", 384, 6, 0.1 | see next 4 rows |
| `…self_attention.head_dim` | `AT:120` | `d_model // num_heads` | 384 // 6 | 64 |
| `…q_proj / k_proj / v_proj` | `AT:125-127` | `nn.Linear(d_model, d_model)` (bias on) | 384 | `weight` (384, 384), `bias` (384) each |
| `…out_proj` | `AT:131` | `nn.Linear(d_model, d_model)` | 384 | (384, 384) + (384) |
| `…attention` | `AT:134` | `ScaledDotProductAttention(dropout)` → `AT:38-40` | 0.1 | only holds a Dropout |
| `…self_attention.dropout` | `AT:136` | `nn.Dropout` | 0.1 | **never used** in `forward` |
| `layers[i].ffn` | `TR:233` | `create_ffn(ffn_type, d_model, d_ff, dropout, activation)` → `FF:305-342` → `PositionWiseFeedForward` `FF:45-65` | "standard", 384, 1536, 0.1, "gelu" | `linear1` (1536, 384)+(1536), `linear2` (384, 1536)+(384) |
| `…ffn.activation` | `FF:63` | `get_activation("gelu")` → `AC:173-201` → `GELU()` `AC:74-76` | `activation`="gelu" | `approximate="tanh"` |
| `layers[i].norm1`, `norm3` | `TR:238`, `TR:241` | `LayerNorm(d_model)` → `NO:46-67` | `norm_type`="layernorm", 384 | `weight` (384) ones, `bias` (384) zeros, `eps`=1e-5 (then overwritten by checkpoint) |
| `layers[i].norm2` | not created | only if cross-attention | — | — |
| `layers[i].dropout` | `TR:250` | `nn.Dropout(dropout)` | 0.1 | identity in eval |
| `model.final_norm` | `LM:94-96` | `LayerNorm(d_model)` (imported lazily at `LM:95`) | `norm_type`="layernorm" | (384) + (384) |
| `model.lm_head` | `LM:104` | `nn.Linear(d_model, vocab_size, bias=False)` | 384, 8192 | weight (8192, 384) |
| tied weights | `LM:109-111` | `self.lm_head.weight = self.token_embedding.weight` | `tie_word_embeddings`=true | **one** (8192, 384) matrix E used twice **[ran: `is` → True]** |
| `tokenizer.tokenizer` | `BB:122` | `Tokenizer.from_file("tokenizer.json")` (Hugging Face, Rust) | — | 8192 vocab, 7932 merges, ByteLevel pre-tokenizer, `add_prefix_space=False`, `post_processor=null` |
| `tokenizer.special_tokens` | `BB:55-60` | looks up `<PAD>`,`<BOS>`,`<EOS>`,`<UNK>` in the vocab | — | `{pad:0, bos:1, eos:2, unk:3}` **[ran]** |

Parameter count: 3,145,728 (E) + 6 × 1,774,464 (layer) + 768 (final norm) = **13,793,280**, matching `output.json`. The PE table is a buffer, not a parameter, and the tied matrix is counted once.

### Blocker found while tracing (belongs to Phase A, but the run can't start without it)

**The committed `submission/best_model.pt` does not match `submission/model_config.json`.** **[ran]**
The checkpoint's own `config.model_config` is d_model=256, num_layers=4, num_heads=4, d_ff=1024, `norm_position="post"`,
epoch 0, step 3017, `checkpoint_dir: checkpoints/tiny` (the 1-epoch tiny post-norm run). `submission_old/best_model.pt` is the same file.
Running `python standalone_inference.py --prompt "Once upon a time,"` from the repo therefore dies at `SI:80` with
`size mismatch for token_embedding.weight: (8192, 256) vs (8192, 384)` and so on.
`output.json` (13,793,280 params, `artifact_size_bytes` 166,991,266) shows the real submission used the small 3-epoch checkpoint,
which is about 160 MB with optimizer state and too big for a normal GitHub push. Guide 2 should say this plainly.
To get real activations for this trace I loaded the committed tiny checkpoint with its own embedded config, and used the
small config with random weights for every shape check. Shapes below are for the small config (the one `model_config.json` describes).

---

## Phase B stops, in call order

Format of every stop:
**Chain** · **Code** · **Already built** · **Imports** · **Why** · **Data in → out** · **Math checkpoint** (Guide 1 section) · **Bugs** · **Placeholders**

---

### B1. Start the clock and hand off to the run

- **Chain:** `SI:229-230 __main__` → `SI:165 main()` → `SI:172` → `SI:173-181 generate_with_runtime(...)` → `SI:99`
- **Code:**
  ```python
  start_time = time.perf_counter()
  generation = generate_with_runtime(runtime=runtime, prompt=args.prompt,
      max_new_tokens=args.max_new_tokens, temperature=args.temperature,
      top_k=args.top_k, top_p=args.top_p, seed=args.seed)
  ```
- **Already built:** `runtime` dict from `load_runtime` (`SI:84-96`). CLI values from `parse_args()` (`SI:152-162`): defaults `max_new_tokens=64`, `temperature=1.0`, `top_k=0`, `top_p=1.0`, `seed=42`, `device="auto"`.
- **Imports:** `time` stdlib (`SI:8`).
- **Why:** the timer starts *after* loading, so `wall_time_sec` measures encode + generate + decode only, not model loading.
- **Data:** `str` prompt + ints/floats → `dict` (returned at B20).
- **Math checkpoint:** none (plumbing).
- **Bugs:** none.
- **Placeholders:** none.

### B2. Re-seed the random number generators

- **Chain:** `SI:108 maybe_set_seed(seed)` → `SI:22-26`
- **Code:**
  ```python
  random.seed(seed); torch.manual_seed(seed)
  if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
  ```
- **Already built:** nothing on the model.
- **Imports:** `random`, `torch` (`SI:6`, `SI:12`).
- **Why:** this is the second seeding (the first is `SI:167`). Building the model at `SI:79` consumed random numbers (default `nn.Linear` / `nn.Embedding` init), so seeding again right before sampling makes `torch.multinomial` at B14 depend only on `--seed`. With the CLI defaults the run is greedy (see B6), so the seed has no effect on the output.
- **Data:** none.
- **Math checkpoint:** 4f (sampling randomness).
- **Bugs:** none.

### B3. Unpack the runtime

- **Chain:** `SI:110-112`
- **Code:** `model = runtime["model"]; tokenizer = runtime["tokenizer"]; device = runtime["device"]`
- **Already built:** all three by `load_runtime` (`SI:65`, `SI:79-82`, `SI:95`).
- **Why:** plain local names for the next steps.
- **Data:** none.

### B4. Text → token ids (`tokenizer.encode`)

- **Chain:** `SI:114` → `ByteLevelBPETokenizer.encode` `BB:93-100` → Hugging Face `Tokenizer.encode(text).ids` (Rust) → `BA:97-105` properties `bos_token_id`, `eos_token_id`
- **Code:**
  ```python
  input_ids_list = tokenizer.encode(prompt, add_special_tokens=True)      # SI:114
  # BB:97-99
  token_ids = self.tokenizer.encode(text).ids
  if add_special_tokens:
      token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
  ```
- **Already built:** `self.tokenizer` (HF object, `BB:122`), `self.special_tokens` (`BB:55-60`), read through `BA:97-105` (`special_tokens.get("bos_token_id", 1)` etc.).
- **Imports:** `SI:19 from src.tokenizer.loading import load_tokenizer` → runs `src/__init__.py` (`L10 from .tokenizer import ...`) → `src/tokenizer/__init__.py:9 from .byte_bpe import ByteLevelBPETokenizer` → `BB:14-15 from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers`. Needs `tokenizers` 0.22.x: **[ran]** tokenizers 1.0.0 removed `trainers`, so the import at `BB:15` fails on the newest release.
- **Why (inside the Rust call):** (1) ByteLevel pre-tokenizer splits on a GPT-2 style regex and maps every byte to a printable char, so a leading space becomes `Ġ`; (2) BPE merges (7932 rules) join bytes into vocabulary pieces; (3) `.ids` keeps only the integer ids (the Encoding object also carries offsets and attention mask, unused here). `post_processor` is `null` in `tokenizer.json`, so HF adds no specials itself; the Python wrapper adds BOS and EOS.
- **Data in → out:** `"Once upon a time,"` → `list[int]` of length 7 **[ran]**:
  `[1, 428, 444, 262, 396, 15, 2]` = `<BOS> | Once | Ġupon | Ġa | Ġtime | , | <EOS>`.
  Without specials: `[428, 444, 262, 396, 15]`.
- **Math checkpoint:** 4a Tokenizer.
- **Bugs:**
  - **EOS is appended to the prompt.** The model then predicts what comes *after an end-of-text marker*. Worse, the shipped model was trained with `add_special_tokens: false` (`configs/report_small_3ep.yaml:24`, `experiments_3ep/exp1_model_size/small_3ep/config.yaml:24`, and the README packs data with `--no_add_special_tokens`), so it never saw BOS or EOS in training. **[ran, committed tiny checkpoint]** first-step prediction:
    - with BOS…EOS (what SI does): top-1 is `","` at 0.114 → output starts `", there was…"`
    - with no specials (as trained): top-1 is `"Ġthere"` at 0.988
    - This is exactly the doubled comma in `output.json`: `"Once upon a time,, there was a little girl…"`.
    - Fix: `tokenizer.encode(prompt, add_special_tokens=False)` at `SI:114` (slicing at `SI:132` still works since it uses `len(input_ids_list)`).
  - Unknown bytes can't happen with byte-level BPE (every byte is in the alphabet), so `<UNK>` never appears here.
- **Placeholders:**
  - **RAG injection point:** retrieved passages are concatenated into `prompt` *before* `SI:114` (string level). Needs a context crop (see B9 bug) because the window is only 512 tokens.
  - **Chat / instruction template:** `src/data/sft_dataset.py:6-13 format_sft_prompt()` exists (`"Instruction: …\nResponse:"`) but SI never calls it; it would wrap `prompt` here too.

### B5. ids → tensor on the right device

- **Chain:** `SI:115`
- **Code:** `input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)`
- **Already built:** `device` from `SI:168 resolve_device()` (`SI:29-34`: "auto" → "cuda" if available else "cpu"); the model was moved there at `SI:81`.
- **Why:**
  - the extra `[...]` adds the batch dimension, because every module expects `(B, T)`;
  - `torch.long` (int64) because `nn.Embedding` indexes rows with integer ids;
  - created directly on `device` so it sits next to the weights (a CPU tensor into a CUDA model would raise).
- **Data in → out:** `list[int]` len 7 → `LongTensor (1, 7)` **[ran]**.
- **Math checkpoint:** 4a → 4b boundary (the id vector `t`).

### B6. Turn CLI knobs into generate() arguments

- **Chain:** `SI:117-119`
- **Code:**
  ```python
  top_k_arg = top_k if top_k > 0 else None
  top_p_arg = top_p if top_p < 1.0 else None
  do_sample = (temperature != 1.0) or (top_k_arg is not None) or (top_p_arg is not None)
  ```
- **Why:** the CLI uses 0 and 1.0 to mean "off"; `generate` uses `None`. `do_sample` is switched on only if some knob is moved away from its default.
- **Data:** ints/floats → `Optional[int]`, `Optional[float]`, `bool`. Defaults give `None, None, False` → **greedy decoding**.
- **Math checkpoint:** 4f.
- **Bugs / traps:**
  - You can't get plain sampling at T=1 with no filters: those exact values make it greedy.
  - Passing only `--top_p 0.9` turns sampling on but top-p does nothing (B13), so you get unfiltered sampling. **[ran]** top_p=0.9, top_p=0.1 and no top_p produce identical tokens with the same seed.

### B7. Enter no-grad and call `model.generate`

- **Chain:** `SI:121-129` → `TransformerLanguageModel.generate` `LM:218-296`
- **Code:**
  ```python
  with torch.no_grad():
      generated = model.generate(input_ids=input_ids, max_new_tokens=max_new_tokens,
          temperature=temperature, top_k=top_k_arg, top_p=top_p_arg, do_sample=do_sample)
  ```
- **Already built:** `model` (`SI:79-82`).
- **Imports:** `SI:18 from src.model.language_model import TransformerLanguageModel` → `src/__init__.py:9` → `src/model/__init__.py:8` → `LM` → `LM:23-30 from ..components import ...` → `src/components/__init__.py` (imports activation, attention, feedforward, normalization, positional, transformer in that order).
- **Why:** `no_grad` stops autograd from recording a graph, which saves memory and time. `generate` also opens its own `no_grad` (`LM:247`), so this one is redundant but harmless.
- **Data:** `(1, 7)` → `(1, 7 + n)` where n ≤ `max_new_tokens`.
- **Note:** `src/generation/generator.py TextGenerator` (which *does* implement top-p) is imported by `src/__init__.py:12` but never used by SI.

### B8. generate(): set up the loop

- **Chain:** `LM:244-248`
- **Code:**
  ```python
  self.eval()
  generated = input_ids
  with torch.no_grad():
      for _ in range(max_new_tokens):
  ```
- **Already built:** every submodule; `self.eval()` walks them all and sets `training=False`, which makes each `nn.Dropout` an identity.
- **Why:** `eval()` again (already done at `SI:82`) guarantees dropout is off even if a caller forgot. `generated` is the growing sequence; each loop step adds one token.
- **Data:** `generated` (1, T), T starts at 7.
- **Math checkpoint:** 4f, the autoregressive loop  t_{n+1} ~ p(· | t_1..t_n).
- **[ran]** `model.training` is `False` after generate.

### B9. One loop step: full forward pass over the whole prefix

- **Chain:** `LM:251 self(generated)` → `nn.Module.__call__` (runs hooks) → `LM:135 forward(input_ids, attention_mask=None, return_hidden_states=False)`
- **Code:** `logits, _ = self(generated)`
- **Why:** to predict token T+1 the model needs logits at the last position. This code re-runs the *entire* prefix every step.
- **Data:** `(1, T)` int64 → `logits (1, T, 8192)`, hidden_states `None`.
- **Bugs:**
  - **No KV cache:** step k processes T₀+k−1 tokens, so n new tokens cost n full forward passes over a growing prefix. **[ran, CPU, small config]** one forward pass is 5.5 ms at T=8, 15.6 ms at T=128 and 55.8 ms at T=512.
  - **No context crop:** `generated` is passed whole. Once T > 512 the PE add fails (F3). With the 7-token sample prompt this happens when `max_new_tokens` > 506; in general when prompt_len + max_new_tokens > 513. **[ran]** T=513 → `RuntimeError: The size of tensor a (513) must match the size of tensor b (512) at non-singleton dimension 1`.
- **Placeholders:** context crop `self(generated[:, -self.config.max_seq_len:])` here; KV cache would pass only `generated[:, -1:]` after the first step (see A1).

#### F1. Read the shape

- **Chain:** `LM:154`
- **Code:** `batch_size, seq_len = input_ids.shape`
- **Why:** `seq_len` (T) sizes the causal mask at F4. `batch_size` is never used afterwards.
- **Data:** `(1, T)` → ints `1, T`.

#### F2. Token embedding: ids → vectors

- **Chain:** `LM:159` → `nn.Embedding.forward` (PyTorch)
- **Code:** `x = self.token_embedding(input_ids)`
- **Already built:** `token_embedding` `LM:58` (`vocab_size`=8192, `d_model`=384, `padding_idx`=`pad_token_id`=0). Same matrix as `lm_head.weight` (tied, `LM:111`).
- **Why:** a row lookup: row t of E for each id t. It is a matmul with a one-hot vector, done as indexing. `padding_idx` only matters in training (row 0 gets no gradient).
- **Data:** `LongTensor (1, T)` → `FloatTensor (1, T, 384)` **[ran]**.
- **Math checkpoint:** 4b Embedding. X = E[t] (equivalently onehot(t)·E).
- **Bugs:** BOS (1) and EOS (2) rows never appeared as inputs in training (trained without specials), so their embeddings are close to their init and are out-of-distribution inputs (see B4).

#### F3. Add sinusoidal positions

- **Chain:** `LM:163-166` → `SinusoidalPositionalEncoding.forward` `PE:78-93`
- **Code:**
  ```python
  if self.config.pos_encoding_type in ["sinusoidal", "learned"]:
      x = self.pos_encoding(x)
  # PE:91-93
  x = x + self.pe[:, :x.size(1)]
  return self.dropout(x)
  ```
- **Already built:** `pos_encoding` `LM:63` → `PE:44-76`: `pe` (1, 512, 384) built from `position` (512,1) × `div_term` (192,) with sin on even columns and cos on odd ones, then `unsqueeze(0)` at `PE:73` to add the batch axis, registered as a buffer at `PE:76` (moves with `.to(device)`, saved in the state dict, not trained). Sizes: `max_seq_len`=512 rows, `d_model`=384 columns. `dropout` p=`dropout`=0.1.
- **Why:**
  - attention by itself ignores order, so position has to be added to the vectors;
  - `[:, :x.size(1)]` slices the first T rows; the leading 1 broadcasts over the batch;
  - dropout is off in eval.
  The `"learned"` branch would call `None` (see Bugs).
- **Data:** `(1, T, 384)` + `(1, T, 384)` → `(1, T, 384)`.
- **Math checkpoint:** 4c. X ← X + P[0:T], P[pos, 2i] = sin(pos / 10000^{2i/d}), P[pos, 2i+1] = cos(…).
- **Bugs:** T > 512 crashes here (B9). `pos_encoding_type="learned"` sets `pos_encoding=None` (`LM:68`) yet this line still calls it → `TypeError`. `"rope"` skips the add and nothing applies RoPE (`LM:196-201` is `pass`), so a rope model would run with **no position info at all**.
- **Placeholders:** RoPE (`PE:96+`, `RotaryPositionalEmbedding`, `inv_freq = None` stub) would be applied to Q and K after A2, not here. With a KV cache, this slice becomes `self.pe[:, start:start+T]`.

#### F4. Build the causal mask

- **Chain:** `LM:171` → `create_causal_mask` `AT:386-406`
- **Code:**
  ```python
  causal_mask = create_causal_mask(seq_len, input_ids.device)
  # AT:401-404
  mask = torch.tril(torch.ones((seq_len, seq_len), device=device))
  mask = mask.view(1, 1, seq_len, seq_len)
  ```
- **Already built:** nothing (a free function). Imported at `LM:28` through `src/components/__init__.py:12`.
- **Why:**
  - `tril` puts ones on and below the diagonal, so position i may look at positions ≤ i;
  - `view(1, 1, T, T)` adds batch and head axes so the mask broadcasts against scores of shape (B, h, T, T);
  - `device=input_ids.device` puts the mask next to the scores;
  - it is rebuilt every step because T changes.
- **Data:** int T → `FloatTensor (1, 1, T, T)` of 1.0/0.0 **[ran]** (dtype float32, not bool).
- **Math checkpoint:** 4d. M_ij = 1 if j ≤ i else 0.

#### F5. Padding-mask branch (skipped)

- **Chain:** `LM:174-185`
- **Code:** `if attention_mask is not None: ... else: mask = causal_mask`
- **Why skipped:** `generate` calls `self(generated)` with no `attention_mask`, so `mask = causal_mask`.
- **If taken:** `create_padding_mask` (`AT:410-428`) gives (B,1,1,T) int, and `causal * padding` broadcasts to (B,1,T,T). The passed `attention_mask` values are ignored; it only acts as an on/off switch and padding is recomputed from `input_ids == pad_token_id`.
- **Placeholder:** batched generation with left padding would need this path, plus position offsets.

#### F6. Hidden-state list

- **Chain:** `LM:188` → `hidden_states = None` (since `return_hidden_states=False`).

#### F7. Decoder stack: 6 times

- **Chain:** `LM:191-205` → `TransformerDecoderLayer.forward` `TR:252-320`
- **Code:**
  ```python
  for layer in self.layers:
      if self.config.pos_encoding_type == "rope":
          pass
      x = layer(x, self_attn_mask=mask)
  ```
- **Already built:** `layers` `LM:74-90`, `num_layers`=6 copies, each with its own weights.
- **Why:** the same block shape is applied 6 times; each layer refines x. The same `mask` object is reused by all 6.
- **Data:** `(1, T, 384)` → `(1, T, 384)` per layer.
- **Math checkpoint:** 4d + 4e (one block = attention sublayer + FFN sublayer).

##### D1. Layer entry: mask fallback (skipped)

- **Chain:** `TR:274-275`. `self_attn_mask` is given, so `create_causal_mask(x.size(1), x.device)` is not called. It only fires when a layer is used by itself (as in `test_transformer_layers`).

##### D2. Pre-norm before attention

- **Chain:** `TR:277` (branch picked by `self.norm_position=="pre"`, `TR:212`, config `norm_position`) → `TR:281 self.norm1(x)` → `LayerNorm.forward` `NO:69-98`
- **Code:**
  ```python
  mean = torch.mean(x, dim=-1, keepdim=True)
  var  = torch.var(x, dim=-1, keepdim=True, unbiased=False)
  x_norm = (x - mean) / torch.sqrt(var + self.eps)
  x_norm = x_norm * self.weight + self.bias
  ```
- **Already built:** `norm1` `TR:238` → `NO:46-64`: `weight` γ (384), `bias` β (384), `eps`=1e-5; `normalized_shape`=`d_model`.
- **Why:**
  - each token's 384 numbers get mean 0 and variance 1, which keeps the scale steady through 6 layers;
  - `keepdim=True` keeps a trailing axis of size 1 so the subtraction broadcasts;
  - `unbiased=False` divides by N, the LayerNorm definition;
  - γ and β are learned so the layer can undo the normalisation where that helps.
- **Data:** `(1, T, 384)` → `(1, T, 384)`; mean/var are `(1, T, 1)`.
- **Math checkpoint:** 4e LayerNorm. LN(x) = γ ⊙ (x − μ)/√(σ² + ε) + β.

##### D3. Self-attention call

- **Chain:** `TR:282` → `MultiHeadAttention.forward` `AT:181-227`
- **Code:** `attn_output, _ = self.self_attention(normed, normed, normed, self_attn_mask)`
- **Why:** self-attention means Q, K and V all come from the same normed x. The attention weights (second return) are thrown away.
- **Data:** three `(1, T, 384)` + mask `(1, 1, T, T)` → `(1, T, 384)` (+ weights `(1, 6, T, T)` discarded) **[ran]**.

###### A1. Project to Q, K, V

- **Chain:** `AT:205-207`
- **Code:** `Q = self.q_proj(query); K = self.k_proj(key); V = self.v_proj(value)`
- **Already built:** `q_proj/k_proj/v_proj` `AT:125-127`, `nn.Linear(384, 384)` each: W (384, 384), b (384). PyTorch computes `x @ W.T + b`.
- **Why:** three different learned views of each token: what it is looking for (Q), what it offers to be matched on (K), and what it hands over (V). All 6 heads are computed in one 384-wide matmul and split afterwards.
- **Data:** `(1, T, 384)` → three `(1, T, 384)`.
- **Math checkpoint:** 4d. Q = XW_Qᵀ + b_Q, K = XW_Kᵀ + b_K, V = XW_Vᵀ + b_V.
- **Unused:** `batch_size = query.size(0)` at `AT:201`.
- **Placeholder, KV cache:** after A2, `K = cat([K_cache, K_new], dim=2)`, `V = cat([V_cache, V_new], dim=2)`, store them back, and feed only the newest token's Q. GQA (`AT:230-382`, all `None` stubs) would shrink K/V to `num_kv_heads`.

###### A2. Split into heads (view + transpose)

- **Chain:** `AT:211-213` → `_split_heads` `AT:138-158`
- **Code:**
  ```python
  x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)   # (1,T,384) → (1,T,6,64)
  x = x.transpose(1, 2)                                            # → (1,6,T,64)
  ```
- **Already built:** `num_heads`=6 (`AT:119`), `head_dim`=64 (`AT:120`), from `num_heads` and `d_model`.
- **Why:**
  - `view` cuts the 384 numbers into 6 slices of 64. No data moves; it is valid because the Linear output is contiguous.
  - `transpose(1, 2)` puts heads before time, so the next matmul runs (T×64)·(64×T) separately for each head as a batched op over the (B, h) axes.
  - The result is a non-contiguous view, which is fine for `matmul`.
- **Data:** `(1, T, 384)` → `(1, T, 6, 64)` → `(1, 6, T, 64)` for each of Q, K, V **[ran]**.
- **Math checkpoint:** 4d. Q = [Q₁ | … | Q₆], Q_h ∈ ℝ^{T×64}.
- **Placeholder:** RoPE rotates Q and K here (after the split, before scores).

###### A3. Scaled dot-product attention

- **Chain:** `AT:217` → `ScaledDotProductAttention.forward` `AT:42-91`
- **Code:**
  ```python
  d_k = query.size(-1)                                                   # 64
  scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)   # (1,6,T,T)
  if mask is not None:
      scores = scores.masked_fill(mask == 0, float('-inf'))
  attention_weights = F.softmax(scores, dim=-1)
  attention_weights = self.dropout(attention_weights)                    # identity in eval
  output = torch.matmul(attention_weights, value)                        # (1,6,T,64)
  ```
- **Already built:** `self.dropout` `AT:40` (p=0.1, off). Nothing else: d_k is read from the tensor.
- **Why, line by line:**
  - `key.transpose(-2, -1)`: (T,64) → (64,T), so Q·Kᵀ gives a T×T table of every query-key dot product.
  - `/ sqrt(64) = 8`: keeps the dot products' spread near 1 so softmax doesn't saturate.
  - `mask == 0` turns the float mask into a bool; future positions get −∞, which becomes exactly 0 after softmax. Row 0 always keeps its diagonal, so no row is all −∞ (no NaN).
  - The mask (1,1,T,T) broadcasts over batch and the 6 heads.
  - `softmax(dim=-1)`: each query row becomes probabilities over keys.
  - The last matmul takes a weighted average of value vectors.
- **Data:** Q, K, V `(1, 6, T, 64)` + mask `(1, 1, T, T)` → scores `(1, 6, T, T)` → weights `(1, 6, T, T)` → output `(1, 6, T, 64)` **[ran]**.
- **Math checkpoint:** 4d. Attention(Q,K,V) = softmax(QKᵀ/√d_h + M′) V, where M′ = 0 where allowed and −∞ where masked.
- **Cost note:** the T×T table is recomputed for every head, layer and step (no cache).

###### A4. Combine heads (transpose + contiguous + view)

- **Chain:** `AT:221` → `_combine_heads` `AT:160-179`
- **Code:**
  ```python
  x = x.transpose(1, 2)                                     # (1,6,T,64) → (1,T,6,64)
  x = x.contiguous().view(batch_size, seq_len, self.d_model) # → (1,T,384)
  ```
- **Why:**
  - this undoes A2, putting time back before heads;
  - after `transpose` the memory order no longer matches the shape, so `view` would fail. `.contiguous()` copies the data into the new order first. **[ran]** `view` without `contiguous()` raises `RuntimeError`;
  - the 6 head outputs of 64 numbers are laid side by side into 384.
- **Data:** `(1, 6, T, 64)` → `(1, T, 6, 64)` → `(1, T, 384)`.
- **Math checkpoint:** 4d. Concat(head₁, …, head₆).

###### A5. Output projection

- **Chain:** `AT:225`, return `AT:227`
- **Code:** `output = self.out_proj(attn_output)`
- **Already built:** `out_proj` `AT:131`, Linear(384, 384).
- **Why:** after the concat, each head's result sits in its own 64-column block. This projection mixes the heads together and maps the result back into the residual space.
- **Data:** `(1, T, 384)` → `(1, T, 384)`.
- **Math checkpoint:** 4d. MHA(X) = Concat(heads) W_Oᵀ + b_O.
- **Bug:** `self.dropout` (`AT:136`) is created but never applied (harmless at inference).

##### D4. First residual

- **Chain:** `TR:283`
- **Code:** `x = x + self.dropout(attn_output)`
- **Already built:** `self.dropout` `TR:250` (identity in eval).
- **Why:** the residual adds the attention result on top of the un-normed x. That keeps a direct path from input to output, so deep stacks train and the original signal is never lost.
- **Data:** `(1, T, 384)` + `(1, T, 384)` → `(1, T, 384)`.
- **Math checkpoint:** 4e residual. x ← x + MHA(LN₁(x)).

##### D5. Cross-attention (skipped)

- **Chain:** `TR:286` → `use_cross_attention` is False (hard-coded at `LM:87`). Its body is `None` stubs; it would only matter for an encoder-decoder model.

##### D6. Pre-norm FFN + second residual

- **Chain:** `TR:296 self.norm3(x)` → `NO:69-98`; `TR:297 self.ffn(normed)` → `PositionWiseFeedForward.forward` `FF:67-84` → `GELU.forward` `AC:78-93`; `TR:298` residual
- **Code:**
  ```python
  normed = self.norm3(x)
  ffn_output = self.ffn(normed)
  x = x + self.dropout(ffn_output)
  # FF:79-82
  x = self.linear1(x); x = self.activation(x); x = self.dropout(x); x = self.linear2(x)
  # AC:93
  return F.gelu(x, approximate=self.approximate)   # "tanh"
  ```
- **Already built:** `norm3` `TR:241` (LayerNorm 384). `ffn` `TR:233` via `create_ffn("standard", ...)` `FF:329-330`: `linear1` Linear(384, 1536), `linear2` Linear(1536, 384) (`FF:56`, `FF:59`), `activation` from `get_activation("gelu")` `FF:63` → `AC:188-201`, `dropout` `FF:65`. Config: `ffn_type`, `d_ff`=1536, `activation`="gelu", `dropout`.
- **Imports:** `TR:21 from .feedforward import create_ffn`; `FF:22 from .activation import get_activation`.
- **Why:**
  - Attention mixes information *across* tokens. The FFN works on each token *by itself*: it widens to 1536, applies a non-linearity, and narrows back to 384, which is where most of the per-token "thinking" capacity sits.
  - The tanh approximation of GELU is used, so it must match what training used (it does: same code).
  - The second residual has the same role as D4.
- **Data:** `(1, T, 384)` → LN `(1, T, 384)` → linear1 `(1, T, 1536)` → GELU `(1, T, 1536)` → linear2 `(1, T, 384)` → + x → `(1, T, 384)` **[ran]**.
- **Math checkpoint:** 4e. FFN(x) = GELU(xW₁ᵀ + b₁)W₂ᵀ + b₂; x ← x + FFN(LN₃(x)).
- **Note:** `get_activation` builds all five activation objects every call (`AC:188-194`) and returns one; this costs a little at construction time only.
- **Placeholders:** `ffn_type` "glu"/"swiglu"/"geglu"/"moe" all return `None` (`FF:331-340`), so selecting them crashes on the first call.

##### D7. Layer return

- **Chain:** `TR:320 return x` → back to `LM:205`. Loop continues with the next of 6 layers.
- **Post-norm branch (`TR:300-318`), not taken here:** attn → residual → norm1, ffn → residual → norm3. Worth a side note because the committed tiny checkpoint is a post-norm model.

#### F8. Final LayerNorm

- **Chain:** `LM:209` → `NO:69-98`
- **Code:** `x = self.final_norm(x)`
- **Already built:** `final_norm` `LM:94-96` (LayerNorm 384) because `norm_type`="layernorm".
- **Why:** in pre-norm, the residual stream is never normalised inside the layers, so it is normalised once before the output head.
- **Data:** `(1, T, 384)` → `(1, T, 384)`.
- **Math checkpoint:** 4e/4f boundary.
- **Bug:** with `norm_type="rmsnorm"`, `final_norm` is `None` (`LM:99`), so this line crashes. The layers' rmsnorm norms are also `None` (`TR:243-246`).

#### F9. LM head → logits, return

- **Chain:** `LM:214`, return `LM:216`
- **Code:** `logits = self.lm_head(x); return logits, hidden_states`
- **Already built:** `lm_head` `LM:104`, Linear(384, 8192, bias=False), weight **is** `token_embedding.weight` (`LM:111`).
- **Why:** a dot product of each position's vector with every row of E gives one score per vocabulary word. Tying means "how much does x look like the embedding of word w" becomes the score for w.
- **Data:** `(1, T, 384)` → `(1, T, 8192)`.
- **Math checkpoint:** 4f. logits = h Eᵀ.
- **Waste:** logits are computed for all T positions, but B10 keeps only the last.

### B10. Keep only the last position

- **Chain:** `LM:252`
- **Code:** `logits = logits[:, -1, :]`
- **Why:** with a causal model, the last row is the prediction for the *next* token; the earlier rows predict tokens we already have.
- **Data:** `(1, T, 8192)` → `(1, 8192)`.
- **Math checkpoint:** 4f. z = logits_T.
- **Placeholder:** compute `lm_head` on `x[:, -1:]` only (saves T−1 rows of a 384×8192 matmul).

### B11. Temperature

- **Chain:** `LM:256`
- **Code:** `logits = logits / temperature`
- **Why:** dividing by τ < 1 sharpens the distribution and τ > 1 flattens it. It runs even in greedy mode, where it has no effect on the argmax for τ > 0.
- **Data:** `(1, 8192)` → `(1, 8192)`.
- **Math checkpoint:** 4f. z/τ.
- **Bug:** τ = 0 → division by zero → inf/NaN. Because 0 ≠ 1.0 sets `do_sample=True`, **[ran]** `torch.multinomial` raises `RuntimeError: probability tensor contains either inf, nan or element < 0`. A guard belongs here (τ = 0 → greedy).

### B12. Top-k filter

- **Chain:** `LM:259-268`
- **Code:**
  ```python
  top_k_values, _ = torch.topk(logits, top_k, dim=-1)        # (1,k)
  min_top_k = top_k_values[:, -1].unsqueeze(-1)              # (1,1)
  logits = torch.where(logits < min_top_k, torch.full_like(logits, float("-inf")), logits)
  ```
- **Why:**
  - `topk` returns values sorted in descending order, so `[:, -1]` is the k-th largest;
  - `unsqueeze(-1)` turns (1,) into (1,1) so it broadcasts across 8192 columns;
  - everything below the k-th value gets −∞, which becomes 0 probability.
- **Data:** `(1, 8192)` → `(1, 8192)`.
- **Math checkpoint:** 4f top-k.
- **Bugs:** ties at the k-th value let more than k tokens through (minor). **[ran]** `--top_k 9000` > V raises `RuntimeError: selected index k out of range` (needs `min(top_k, V)`).

### B13. Top-p filter (does nothing)

- **Chain:** `LM:271-274`
- **Code:** `if top_p is not None: pass`
- **Bug:** nucleus sampling is not implemented on this path **[ran]**. A working version exists at `src/generation/generator.py:193-233 _top_p_filtering` (sort, softmax, cumsum, shift right, scatter −∞ back) and could be copied here.
- **Math checkpoint:** 4f top-p (marked "not active").

### B14. Pick the next token: sample or argmax

- **Chain:** `LM:277-285`
- **Code:**
  ```python
  if do_sample:
      probs = F.softmax(logits, dim=-1)
      next_token = torch.multinomial(probs, num_samples=1)       # (1,1)
  else:
      next_token = torch.argmax(logits, dim=-1, keepdim=True)    # (1,1)
  ```
- **Why:**
  - softmax turns scores into probabilities; `multinomial` draws one id with those probabilities, using the RNG seeded in B2;
  - greedy takes the single highest score;
  - both return shape (B, 1); `keepdim=True` exists so greedy matches multinomial's shape and B15's `cat` works for both.
- **Data:** `(1, 8192)` → `LongTensor (1, 1)`.
- **Math checkpoint:** 4f. p = softmax(z/τ); t_{n+1} ~ p, or t_{n+1} = argmax z.
- **Default CLI path:** greedy. On the sample prompt with the committed checkpoint, step 1 picks `","` (id 15).

### B15. Append

- **Chain:** `LM:289`
- **Code:** `generated = torch.cat([generated, next_token], dim=-1)`
- **Why:** this grows the sequence along the time axis, and the next loop step reads the whole thing. The comment's hint `next_token.unsqueeze(-1)` is not needed, because next_token is already (B,1).
- **Data:** `(1, T)` + `(1, 1)` → `(1, T+1)`.
- **Math checkpoint:** 4f autoregression.

### B16. Stop condition

- **Chain:** `LM:293-294`
- **Code:** `if (next_token == self.config.eos_token_id).all(): break`
- **Already built:** `self.config.eos_token_id` = 2 (`model_config.json`).
- **Why:** it stops early once every sequence in the batch has emitted EOS. The EOS has already been appended at B15, so it is part of the output ids.
- **Bug / trap:** the model was trained without EOS tokens, so it almost never predicts one. **[ran]** P(EOS) at step 1 = 1.8e-6. There was no EOS in 200 greedy steps, and `output.json` shows `num_generated_tokens: 64` = `max_new_tokens`. In practice the loop always runs to `max_new_tokens`.
- **Placeholders:** stop strings, a max-time limit, and per-sequence finished flags for batches > 1.

### B17. Leave generate

- **Chain:** `LM:296 return generated` → back to `SI:122`
- **Data:** `(1, 7 + n)` int64.

### B18. Tensor → Python list, split off the response

- **Chain:** `SI:131-132`
- **Code:**
  ```python
  full_ids = generated[0].tolist()
  response_ids = full_ids[len(input_ids_list):]
  ```
- **Why:** `[0]` drops the batch axis and `.tolist()` moves the ids to Python ints (on CPU) for the tokenizer. Slicing by the *encoded* prompt length, BOS and EOS included, leaves only the new tokens.
- **Data:** `(1, 7+n)` → `list[int]` (7+n) → `list[int]` (n).

### B19. ids → text (`tokenizer.decode`, twice)

- **Chain:** `SI:134-135` → `ByteLevelBPETokenizer.decode` `BB:102-111` → HF `Tokenizer.decode(ids, skip_special_tokens=False)`
- **Code:**
  ```python
  generated_text = tokenizer.decode(full_ids, skip_special_tokens=True)
  response_text  = tokenizer.decode(response_ids, skip_special_tokens=True)
  # BB:107-111
  special_ids = set(self.special_tokens.values())          # {0,1,2,3}
  ids = [t for t in token_ids if t not in special_ids]
  return self.tokenizer.decode(ids, skip_special_tokens=False)
  ```
- **Already built:** `self.special_tokens` (`BB:55-60`), HF decoder `ByteLevel` from `tokenizer.json`.
- **Why:**
  - the Python side removes PAD/BOS/EOS/UNK itself, then the HF ByteLevel decoder maps the pieces back to bytes and then to UTF-8 (`Ġ` → space);
  - it is decoded twice so the JSON has both the full text and the continuation alone;
  - decoding the response separately (not by slicing the string) avoids guessing where the prompt text ends.
- **Data:** `list[int]` → `str`. Real (`output.json`): `generated_text` = `"Once upon a time,, there was a little girl named Lily…"`, `response_text` = `", there was…"`.
- **Math checkpoint:** 4a (inverse).
- **Bugs:** `<UNK>` ids are silently dropped. If a multi-byte character were split across the prompt/response boundary, each half would decode to U+FFFD (theoretical for this English model).

### B20. Package the generation result

- **Chain:** `SI:137-149`; `count_parameters` `SI:37-40`
- **Code:** dict with `generated_text`, `response_text`, `num_generated_tokens=len(response_ids)`, `parameter_count=count_parameters(model)`, `artifact_paths`, `dtype`, `extra`.
- **Why:** this is the grader's required schema. `count_parameters` sums `p.numel()` over `model.parameters()`, which removes duplicates, so the tied E counts once: 13,793,280.
- **Note:** `num_generated_tokens` counts a final EOS if one was generated.

### B21. Stop the clock, compute metrics, print JSON

- **Chain:** back in `main` `SI:182-226`, then `SI:230 raise SystemExit(main())`
- **Code:**
  ```python
  wall_time_sec = time.perf_counter() - start_time
  seconds_per_generated_token = wall_time_sec / num_generated_tokens ...
  tokens_per_second = num_generated_tokens / wall_time_sec ...
  result = {...}; json_text = json.dumps(result, ensure_ascii=False, indent=2)
  if args.output_json: Path(...).write_text(json_text + "\n")
  sys.stdout.write(json_text + "\n"); return 0
  ```
- **Why:**
  - the throughput numbers include tokenize + decode, not model load;
  - `total_artifact_size_bytes` (`SI:43-49`) adds up the sizes of the 4 listed files, resolved relative to `PACKAGE_DIR`; it does not include `src/`;
  - `ensure_ascii=False` keeps non-ASCII characters readable;
  - `SystemExit(0)` gives the process exit code 0.
- **Data:** → JSON on stdout (and optionally a file). Real values: `output.json` (CUDA, 64 tokens, 0.567 s, 112.9 tok/s).

---

## Bug list (run phase), in path order

| # | Where | What | Verified |
|---|---|---|---|
| 0 | `SI:80` (Phase A) | committed `best_model.pt` is the tiny post-norm checkpoint (d=256, 4 layers); `model_config.json` is small (d=384, 6 layers); strict load fails | ran |
| 1 | `SI:114` | prompt wrapped as BOS…EOS, but the model was trained without specials → first token `","` (0.11) instead of `" there"` (0.99); this is the `",,"` in output.json | ran |
| 2 | `SI:117-119` | defaults mean greedy; you can't get plain T=1 sampling; `--top_p` alone gives unfiltered sampling | ran |
| 3 | `LM:251` | no context crop: prompt_len + max_new_tokens > 513 → shape crash in `PE:91` | ran |
| 4 | `LM:251` | no KV cache: whole prefix recomputed every step | ran (timings) |
| 5 | `LM:256` | temperature 0 → NaN → multinomial error | ran |
| 6 | `LM:262` | top_k > 8192 → topk error | ran |
| 7 | `LM:271-274` | top-p is `pass` | ran |
| 8 | `LM:293` | EOS is basically never produced (P≈1e-6), so the loop always hits max_new_tokens | ran |
| 9 | `AT:136` | `MultiHeadAttention.dropout` unused | read |
| 10 | `LM:68`, `LM:66`+`196-201`, `LM:99`, `TR:221`, `FF:331-340` | learned PE / RoPE / RMSNorm / GQA / GLU-MoE configs are `None` stubs (crash or silently drop positions for rope) | read |
| 11 | `BB:15` | `from tokenizers import trainers` breaks on tokenizers 1.0; pin 0.22.x | ran |
| 12 | `LM:116-133` | `_init_weights` is all `pass` (no effect at inference since weights are loaded; matters for training) | read |

## Placeholder map (where future features plug into the run)

| Feature | Plug-in point | What changes |
|---|---|---|
| RAG | before `SI:114` | retrieve, then prepend passages to `prompt`; needs a crop (#3) and a token budget |
| Chat / instruction template | before `SI:114` | `format_sft_prompt()` from `src/data/sft_dataset.py:6` |
| Context crop | `LM:251` | `self(generated[:, -self.config.max_seq_len:])` |
| KV cache | `AT:205-213`, `LM:159-171`, `LM:251` | cache K/V per layer; feed only the new token; offset PE slice and mask |
| RoPE | `AT` after `_split_heads` (A2); `LM:196-201` | rotate Q, K; `PE:96+` stub needs `inv_freq` |
| Top-p | `LM:271-274` | port `generator.py:193-233` |
| Temperature guard | `LM:256` | τ ≤ 0 → greedy |
| Logit processors (repetition penalty, banned ids) | between `LM:252` and `LM:256` | edit `logits` (1, V) |
| Last-position-only head | `LM:214` | `self.lm_head(x[:, -1:])` during generation |
| Batched generation | `LM:174-185`, `LM:293` | pass `attention_mask`, per-row finished flags |
| Training lane (later) | `LM:135-216` same forward, `src/training/*` | `forward` reused with targets; dropout active; `_init_weights` must be filled |

## Notes for the assembler

- Guide 1 cites `_init_weights` as `language_model.py:401-418`. The file has 388 lines; the real range is **116-133**. Guide 1 also says "none were executed"; everything marked [ran] above now has been.
- Good spot for the one useful play button: step the generate loop (B9→B16) one token at a time, showing T growing, the (T×T) mask growing, and the chosen token. Real step-1 data (committed checkpoint, sample prompt): top-5 `, .114 | . .082 | Ġand .057 | Ġlittle .054 | Ġwas .044`.
- The scripts used for the [ran] checks are not in the repo; they loaded `submission/src` directly with forward hooks on every module.
