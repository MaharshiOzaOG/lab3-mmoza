# 08 · Generation: from a prompt to a story, one token at a time

[← 07 Training loop](07_training_loop.md) · **08** · [09 Extras, tests, findings →](09_extras_tests_findings.md) · [map](README.md#the-map)

> [!TIP]
> **Hardware analogy.** Generation is a **sequential feedback loop**: each output token is fed back as the next input,
> so step *n+1* cannot start before step *n* finishes (a true data dependency — no amount of parallel hardware removes it).
> Inside one step, everything is parallel; across steps, nothing is. Training never had this problem because all targets
> were known in advance (teacher forcing + the causal mask).

```mermaid
flowchart TB
    subgraph ENTRY["two entry points"]
        GS["scripts/generate_text.py main()"]
        SI["submission/standalone_inference.py"]
    end
    GS --> LD["load: torch.load → ModelConfig.from_dict → TransformerLanguageModel → load_state_dict"]
    SI --> LD2["load_runtime: ModelConfig.load(model_config.json) → load_state_dict(strict=True)"]
    LD --> TG["TextGenerator.generate(prompt)"]
    LD --> BS["BeamSearchGenerator.generate  (--beam_width > 1)"]
    LD --> CMP["compare_sampling_strategies  (--compare)"]
    CMP --> TG
    LD2 --> MG["model.generate()"]
    TG --> ENC["tokenizer.encode(prompt, True)  → [BOS] … [EOS]"]
    ENC --> LOOP
    subgraph LOOP["_generate_tokens: repeat max_new_tokens times"]
        direction LR
        F["model(generated)<br/>(N, T) → (N, T, 8192)"] --> LAST["logits[:, -1, :] / temperature"]
        LAST --> K["_top_k_filtering"] --> P["_top_p_filtering"] --> SMP["softmax → multinomial<br/>or argmax"]
        SMP --> CAT["torch.cat([generated, next])"]
        CAT -->|"T grows by 1"| F
    end
    LOOP --> DEC["tokenizer.decode(ids, skip_special_tokens=True)"]
    MG --> DEC
    DEC --> OUT(["text"])
```

---

<a id="g_script"></a>
### Box 53 · `generate_text.py → main()`

| | |
|---|---|
| 📍 **Where** | [`main` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/generate_text.py#L44-L212 "scripts/generate_text.py::main") |
| 📞 **Called by** | you: `python scripts/generate_text.py --checkpoint checkpoints/tiny/best_model.pt --tokenizer assets/tokenizers/english_bytebpe_8k.json --prompt "Once upon a time" --top_k 50` |
| ⚙️ **Computes** | device → `load_tokenizer` → load model (Box 54) → one of: `TextGenerator.generate` (default), `BeamSearchGenerator` (`--beam_width`), `compare_sampling_strategies` (`--compare`) |
| ➡️ **Output** | printed samples |

| Flag | Goes to | Effect |
|---|---|---|
| `--temperature`, `--top_k`, `--top_p`, `--greedy` | `TextGenerator.generate` | sampling knobs (below) |
| `--num_samples N` | `generate(num_return_sequences=N)` | prompt repeated N times → one batched loop |
| `--beam_width W --length_penalty α` | `BeamSearchGenerator` | deterministic search |
| `--compare` | `compare_sampling_strategies` | runs 6 preset strategies on the same prompt |

<a id="g_load"></a>
### Box 54 · Loading: checkpoint → identical model

| | |
|---|---|
| 📍 **Where** | [in `generate_text.main` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/generate_text.py#L138-L155 "scripts/generate_text.py::main@checkpoint = torch.load..model.eval()") · [`maybe_strip_module_prefix` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/generate_text.py#L28-L41 "scripts/generate_text.py::maybe_strip_module_prefix") · standalone: [`load_runtime` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/submission/standalone_inference.py#L60-L96 "submission/standalone_inference.py::load_runtime") |
| ⚙️ **Computes** | `checkpoint["config"]["model_config"]` → `ModelConfig.from_dict` → build the empty model → copy 69 tensors in **by name** → `.eval()` |
| ➡️ **Returns → goes to** | a model in eval mode (dropout off) → `TextGenerator(model, tokenizer, device)` |

```python
checkpoint = torch.load(args.checkpoint, map_location=device)
model_config = checkpoint.get("config", {}).get("model_config")   # dict saved by train_model.py
model_config = ModelConfig.from_dict(model_config)
model = TransformerLanguageModel(model_config)
state_dict = maybe_strip_module_prefix(checkpoint["model_state_dict"])  # "module.layers.0…" -> "layers.0…"
model.load_state_dict(state_dict)
```

> [!IMPORTANT]
> `load_state_dict` matches tensors **by name and shape**. That is the whole contract between training and inference —
> and the reason the architecture must be rebuilt exactly. It is also how you would load *foreign* open weights into
> your own implementation: same module names (or a rename map) + same shapes.

---

<a id="g_gen"></a>
### Box 55 · `TextGenerator.generate(prompt, …)`

| | |
|---|---|
| 📍 **Where** | [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L33-L37 "src/generation/generator.py::TextGenerator.__init__") · [`generate` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L39-L97 "src/generation/generator.py::TextGenerator.generate") |
| 📞 **Called by** | `generate_text.main`, `compare_sampling_strategies`, `generate_batch` |
| ⚙️ **Computes** | `encode(prompt, True)` → `tensor([ids])` (1, T) → `repeat(N, 1)` → `_generate_tokens(...)` → `decode` each row |
| ➡️ **Returns** | `list[str]` (prompt + continuation, specials removed) |

[`generate_batch` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L235-L262 "src/generation/generator.py::TextGenerator.generate_batch") just loops `generate` over several prompts (no real batching, because prompts of different lengths would need padding + a padding mask).

<a id="g_loop"></a>
### Box 57 · `_generate_tokens`: the autoregressive loop

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L99-L166 "src/generation/generator.py::TextGenerator._generate_tokens") |
| 📞 **Called by** | `TextGenerator.generate` |
| ⚙️ **Computes** | `max_new_tokens` iterations of: full forward → last logits → filters → pick → append |
| ➡️ **Returns** | `(N, T + new)` IDs |

```python
generated = input_ids
for _ in range(max_new_tokens):
    logits, _ = self.model(generated)          # re-runs ALL positions every step (no KV cache)
    logits = logits[:, -1, :]                  # (N, 8192): only the newest position's prediction
    if temperature != 1.0: logits = logits / temperature
    if top_k is not None:  logits = self._top_k_filtering(logits, top_k)
    if top_p is not None:  logits = self._top_p_filtering(logits, top_p)
    if do_sample:
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
    else:
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
    generated = torch.cat([generated, next_token], dim=-1)
    if (next_token == self.tokenizer.eos_token_id).all():
        break
```

![generation cost](figures/08_generation_cost.png)

Positions `0 … T-2` give the *same* answers as in the previous iteration — they are recomputed only because nothing
is cached. A KV cache would keep each layer's K and V and feed only the newest token ([06 §5](06_hardware_view.md#kv)).
Also: there is no guard against `T` exceeding `max_seq_len = 512`; past that, `pe[:, :T]` is too short and the add fails.

<a id="g_last"></a>
### Box 60 · `logits[:, -1, :] / temperature`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L129-L134 "src/generation/generator.py::TextGenerator._generate_tokens@logits = logits[:, -1, :]..logits = logits / temperature")
— Dividing logits by *T* before softmax is `p ∝ p_original^(1/T)`: *T* < 1 sharpens (more confident, more repetitive),
*T* > 1 flattens (more diverse, more nonsense).

![next token](figures/08_next_token.png)

*Real distribution after "Once upon a time, there was a little": `␣girl` 0.72, `␣boy` 0.20, then a long tail.*

<a id="g_topk"></a>
### Box 61 · `_top_k_filtering(logits, k)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L168-L191 "src/generation/generator.py::TextGenerator._top_k_filtering") `torch.topk` → a tensor full of `−inf` → `scatter_` the
*k* kept values back to their vocabulary positions. After softmax, everything outside the top-*k* has probability exactly 0.

<a id="g_topp"></a>
### Box 62 · `_top_p_filtering(logits, p)` (nucleus)

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L193-L233 "src/generation/generator.py::TextGenerator._top_p_filtering")

```python
sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
sorted_indices_to_remove = cumulative_probs > top_p
sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()  # shift right: keep the token that crosses p
sorted_indices_to_remove[..., 0] = False                                        # always keep the best token
```

Top-k keeps a **fixed count**; top-p keeps a **fixed probability mass**, so it adapts: 2 tokens when the model is sure
(`girl`/`boy` = 0.92 above), hundreds when it is not.

<a id="g_sample"></a>
### Box 63 · pick the token, append, maybe stop

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L147-L163 "src/generation/generator.py::TextGenerator._generate_tokens@if do_sample..if (next_token == self.tokenizer.eos_token_id).all()")
`multinomial` draws one ID with probability = softmax value (random, uses the torch RNG → seed for repeatability);
`argmax` is greedy (deterministic). The loop stops early only if **every** row just produced `<EOS>` — which, for this
model, essentially never happens: measured **P(`<EOS>`) = 8 × 10⁻¹⁰** (rank 6 248 of 8 192) right after
*"The dog was happy. The end."*, because `<EOS>` never appeared in the training targets ([02 · F2](02_tokenizer.md#eos-warning)).

### Real outputs of the repo checkpoint (prompt "Once upon a time", 30 new tokens, seed 0)

| Strategy | Output (current code, prompt ends in `<EOS>`) |
|---|---|
| Greedy | Once upon a time. She was a big, and a big. She was very happy. She was very happy and she was very happy. |
| T = 0.7 | Once upon a time. She liked to sing. He was going to play with her gift and thanked the excited to do not know what she could get. |
| T = 1.5 | Once upon a time office colours effort inside, a He Smith received Mom was rabbit applauded gift loved to puzzle joy were,,The special… |
| top-k 50 | Once upon a time. She liked to the sky, so excited. She loved it with a. She was very many, she would be more she had to take it |
| top-p 0.9 | Once upon a time!" and Dad inside, a He lived in a big duck. He loved to go to were,, and special toy John. He was very sad |
| **Beam 4** | **Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, she went to play with her mom.** |

Greedy repeats itself (a classic loop: the most likely continuation of "very happy" is more "very happy"); T = 1.5
falls apart; beam search recovers the story template despite the `<EOS>` handicap, because it scores whole sequences.

---

<a id="g_beam"></a>
### Box 65 · `BeamSearchGenerator.generate(prompt, max_new_tokens, length_penalty)`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L294-L348 "src/generation/generator.py::BeamSearchGenerator.generate") |
| 📞 **Called by** | `generate_text.main` when `--beam_width > 1` |
| ⚙️ **Computes** | keep `W` sequences with their summed log-probs; each step expand each by its top-`W` tokens (`W²` candidates), rank by `score / len^α`, keep the best `W` |
| ➡️ **Returns** | the best sequence, decoded |
| 💸 **Cost** | `W` separate forward passes per step (beams are looped, not batched) → `W ×` the sampling cost |

<a id="g_stand"></a>
### Box 58 · `submission/standalone_inference.py`

| | |
|---|---|
| 📍 **Where** | [`load_runtime` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/submission/standalone_inference.py#L60-L96 "submission/standalone_inference.py::load_runtime") · [`generate_with_runtime` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/submission/standalone_inference.py#L99-L149 "submission/standalone_inference.py::generate_with_runtime") · [`main` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/submission/standalone_inference.py#L165-L226 "submission/standalone_inference.py::main") |
| 📞 **Called by** | you, or [`validate_submission_inference.py`](09_extras_tests_findings.md#validator) as a subprocess |
| ⚙️ **Computes** | loads `tokenizer.json`, `model_config.json`, `best_model.pt` from its own folder (with its own `src/` copy) → `model.generate(...)` → times it |
| ➡️ **Output** | one JSON object on stdout: `generated_text`, `response_text`, `num_generated_tokens`, `tokens_per_second`, `parameter_count`, `artifact_size_bytes`, … |

`do_sample` is derived: sampling only if `temperature != 1` or `top_k > 0` or `top_p < 1`; the grader default
(`1.0 / 0 / 1.0`) therefore means **greedy**.

> [!CAUTION]
> **Finding F1.** In the repo as committed, `submission/model_config.json` describes the **small** model
> (d = 384, 6 layers) but `submission/best_model.pt` contains the **tiny post-norm** model (d = 256, 4 layers). With
> `strict=True`, `load_state_dict` raises *size mismatch* — so this script fails if run from the repo. (The
> `lab3_submission_check/output.json` report shows the run that *did* work on the GPU machine: 13.79 M params,
> 167 MB artifacts, 112.9 tokens/s — that `best_model.pt` was the small one and was not committed, probably because
> it is over GitHub's 100 MB file limit.)

<a id="g_mgen"></a>
### Box 59 · `TransformerLanguageModel.generate(...)`

| | |
|---|---|
| 📍 **Where** | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L218-L296 "src/model/language_model.py::TransformerLanguageModel.generate") |
| 📞 **Called by** | `standalone_inference.generate_with_runtime` |
| ⚙️ **Computes** | same loop as `_generate_tokens`, inside the model; top-k via `torch.where(logits < kth, −inf, logits)` |
| ⚠️ **Difference** | the `top_p` branch is `pass` → **top-p is silently ignored** in the graded path |
| ➡️ **Returns** | `(B, T + new)` IDs |

### `compare_sampling_strategies(model, tokenizer, prompt, device)`

[↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L352-L389 "src/generation/generator.py::compare_sampling_strategies") builds one `TextGenerator` and prints the output of 6 presets
(greedy, T = 0.7, T = 1.5, top-k 50, top-p 0.9, top-k 50 + top-p 0.9) — `generate_text.py --compare`.

**Next:** everything else in the repo, the tests, and the list of findings → [09](09_extras_tests_findings.md)
