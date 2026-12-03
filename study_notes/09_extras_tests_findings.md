# 09 · Everything else: quantization bonus, submission validator, SFT stubs, tests, and findings

[← 08 Generation](08_generation.md) · **09** · [10 Function index →](10_function_index.md) · [map](README.md#the-map)

---

<a id="quant"></a>
## 1. `scripts/quantization_bonus.py`: same checkpoint, different number formats

```mermaid
flowchart LR
    CK[("best_model.pt")] --> LC["load_checkpoint"] --> BMC["build_model_config<br/>(model_config / model / default)"]
    BMC --> CBM["create_base_model<br/>strip_module_prefix + load_state_dict"]
    CBM --> PV{"prepare_variant(fmt)"}
    PV -->|"fp32"| A["model as is"]
    PV -->|"fp16 / bf16 (CUDA only)"| B["deepcopy().half() / .to(bfloat16)"]
    PV -->|"int8 (CPU)"| C["torch.quantization.quantize_dynamic<br/>{nn.Linear} → qint8"]
    A --> BF["benchmark_forward<br/>warmup + timed runs of model(input_ids)"]
    B --> BF
    C --> BF
    BF --> R["latency · get_model_disk_size_mb · maybe_peak_memory_mb · top_tokens"]
    R --> J[("JSON report (--output_json)")]
```

| Function | Where | Computes |
|---|---|---|
| `build_model_config` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L57-L82 "scripts/quantization_bonus.py::build_model_config") | tries `checkpoint["config"]["model_config"]`, then a `model:` section, then `get_small_config()` |
| `create_base_model` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L85-L91 "scripts/quantization_bonus.py::create_base_model") | build + load weights + eval |
| `prepare_variant` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L100-L122 "scripts/quantization_bonus.py::prepare_variant") | makes the fp32 / fp16 / bf16 / int8 copy |
| `benchmark_forward` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L125-L139 "scripts/quantization_bonus.py::benchmark_forward") | average time of one **full forward** over the prompt (not generation) with `cuda.synchronize` around the timer |
| `get_model_disk_size_mb` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L94-L97 "scripts/quantization_bonus.py::get_model_disk_size_mb") | `torch.save(state_dict)` to a temp file and measure it |
| `top_tokens` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/quantization_bonus.py#L148-L158 "scripts/quantization_bonus.py::top_tokens") | top-5 next-token probabilities → shows if quantization changed the prediction |

**Measured here (CPU, repo checkpoint, prompt "Once upon a time, there was a little", 20 runs):**

| Format | Forward latency | State size | Top-1 next token |
|---|---:|---:|---|
| fp32 | 2.62 ms | 20.6 MB | `.` 0.885 |
| int8 (dynamic, `nn.Linear` only) | 3.09 ms | **13.6 MB** | `.` 0.873 |

> [!NOTE]
> **Why only −34 % size and no speed-up** (connects to your Lab 2):
> * `quantize_dynamic` only converts `nn.Linear`. The 8.4 MB **embedding stays FP32**, and `lm_head` (an `nn.Linear`)
>   gets its *own* int8 copy — the **weight tying is broken**: 8.4 (fp32 embedding) + 2.1 (int8 lm_head) + 3.2 (int8 layers) ≈ 13.6 MB.
> * At 10 tokens × 256 features the matmuls are tiny; quantize/dequantize of activations on every call costs more
>   than the int8 GEMM saves. Int8 pays off when weights dominate memory traffic (big `d`, batch-1 decoding).

---

<a id="validator"></a>
## 2. `scripts/validate_submission_inference.py`

| | |
|---|---|
| 📍 **Where** | [`main` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/validate_submission_inference.py#L47-L120 "scripts/validate_submission_inference.py::main") · [`parse_args` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/validate_submission_inference.py#L34-L44 "scripts/validate_submission_inference.py::parse_args") |
| ⚙️ **Computes** | runs `python standalone_inference.py --prompt … --seed …` as a **subprocess in the script's own folder**, parses stdout as JSON, checks that all `REQUIRED_KEYS` are present |
| ➡️ **Output** | exit code 0 + summary, or the child's stdout/stderr on failure |
| 🔗 **Checks** | [`standalone_inference.py`](08_generation.md#g_stand); the result of a passing run is `lab3_submission_check/submission/output.json` |

---

## 3. Optional / Part-3 scripts (not on the training path)

| Script / helper | Where | What it does | Status |
|---|---|---|---|
| `download_sample_dataset.py` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/download_sample_dataset.py#L80-L128 "scripts/download_sample_dataset.py::main") | stdlib-only download of e.g. TinyShakespeare → groups lines → JSONL | ✅ (used with the char tokenizer config) |
| `download_sft_dataset.py` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/download_sft_dataset.py#L130-L203 "scripts/download_sft_dataset.py::main") | samples a Dolly instruction subset, formats with `format_sft_prompt`, writes JSONL + README | ✅ |
| `format_sft_prompt` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/sft_dataset.py#L6-L13 "src/data/sft_dataset.py::format_sft_prompt") | `"Instruction: …\nInput: …\nResponse:"` | ✅ |
| `train_sft.py` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_sft.py#L15-L35 "scripts/train_sft.py::main") | prints "not included" and `exit(1)` | stub |
| `test_tokenizer.py` | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/test_tokenizer.py#L57-L132 "scripts/test_tokenizer.py::main") | loads a tokenizer, prints encode/decode round-trips | ✅ |

---

<a id="tests"></a>
## 4. Tests: `python -m pytest -q` → **34 passed, 3 failed**

| File | Tests | What they pin down | Result |
|---|---:|---|---|
| [`tests/test_attention.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_attention.py "tests/test_attention.py") | 14 | SDPA shapes / masking / row-sums, MHA shapes + grads, **GQA**, mask helpers | 12 ✅ · **2 ❌** (`test_gqa_output_shape`, `test_gqa_equivalence_to_mha`) |
| [`tests/test_model.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_model.py "tests/test_model.py") | 11 | config validation + serialisation, forward, mask, grads, param count, tied embeddings, other architectures | 10 ✅ · **1 ❌** (`test_different_architectures` builds a GQA model) |
| [`tests/test_training_modules.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_training_modules.py "tests/test_training_modules.py") | 5 | `collate_fn`, `create_dataloader`, loss ignores PAD, `MetricsTracker`, scheduler factory | 5 ✅ |
| [`tests/test_part2_integration.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_part2_integration.py "tests/test_part2_integration.py") | 3 | generation runs, one training step lowers loss, save/load round-trip | 3 ✅ |
| [`tests/test_tokenizer_part2.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_tokenizer_part2.py "tests/test_tokenizer_part2.py") | 3 | teaching BPE: merges, round-trip, merge priority survives save/load | 3 ✅ |
| [`tests/test_generation_module.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/tests/test_generation_module.py "tests/test_generation_module.py") | 1 | greedy `TextGenerator` runs | 1 ✅ |

All three failures are the same cause: [`GroupedQueryAttention`](05_components.md#todo) is not implemented
(`self.self_attention = None` → `TypeError: 'NoneType' object is not callable`). The baseline path does not use GQA.

---

<a id="findings"></a>
## 5. Findings: things worth knowing (verified by running the code)

| # | Severity | Finding | Evidence | Fix idea |
|---|---|---|---|---|
| **F1** | 🔴 breaks | `submission/model_config.json` = small (d 384, 6 L) but `submission/best_model.pt` = tiny post-norm (d 256, 4 L, epoch 1, val 4.43) → `standalone_inference.py` fails with *size mismatch* | [08 · Box 58](08_generation.md#g_stand) | commit a matching pair (e.g. write `model_config.json` from `checkpoint["config"]["model_config"]`), or keep the big file out of git and document where it lives |
| **F2** | 🟠 quality | prompts are encoded **with** `<BOS> … <EOS>`, but training data had **no** specials → the model conditions on an unseen `<EOS>`; it also never learns to emit `<EOS>` (P = 8e-10), so generation never stops early | [02 · warning](02_tokenizer.md#eos-warning) | encode prompts with `add_special_tokens=False` (or strip the trailing EOS); or prepare data **with** specials so EOS is learned |
| **F3** | 🟡 training | `_init_weights` is all `pass` → embedding N(0,1) tied to `lm_head` → initial loss ≈ 202 instead of ≈ 9 | [04 · init](04_model_forward.md#init-note) | `normal_(0, 0.02)` for Linear/Embedding, zero biases |
| **F4** | 🟡 schedule | first optimizer step runs at the full lr (scheduler edits lr only after step 1) | [07 · scheduler](07_training_loop.md#t_sched) | call `scheduler.step()` once at construction, or compute lr *before* `optimizer.step()` |
| **F5** | ⚪ latent | `total_steps = len(loader) × epochs` counts batches, not optimizer steps | [07 · scheduler](07_training_loop.md#t_sched) | divide by `gradient_accumulation_steps` |
| **F6** | ⚪ metric | perplexity averaged per batch (≥ exp(mean loss)); batches weighted equally regardless of token count | [07 · metrics](07_training_loop.md#s_metrics) | accumulate summed loss and token counts |
| **F7** | ⚪ API | `forward(attention_mask=…)` only uses the mask as a flag; the padding mask is recomputed from `input_ids` | [04 · forward](04_model_forward.md#m_fwd) | build `padding_mask` from `attention_mask` |
| **F8** | ⚪ API | `model.generate(top_p=…)` silently ignores `top_p` (branch is `pass`) — this is the graded path | [08 · Box 59](08_generation.md#g_mgen) | reuse `TextGenerator._top_p_filtering` |
| **F9** | ⚪ I/O | when val improves, `checkpoint_epoch_N.pt` is written twice | [07 · checkpoint](07_training_loop.md#f_ckpt) | save once with `is_best` |
| **F10** | ⚪ perf | no KV cache; no guard for `T > max_seq_len` in the generators | [08 · loop](08_generation.md#g_loop) | add a cache; crop to the last 512 tokens |
| **F11** | ⚪ unused | `estimate_mfu` double-counts backward (×3 on top of 6N) and is never called | [06](06_hardware_view.md) | drop the extra `* 3` |
| **F12** | ⚪ fragile | `LanguageModelingLoss` uses `.view(-1)`, which raises on non-contiguous targets (e.g. a slice `ids[:, 1:]`) | — | use `.reshape(-1)` |
| **F13** | ⚪ hardware | all configs train in FP32 with `use_amp: false` → no tensor cores on the RTX 2080 Ti | [06 §3](06_hardware_view.md#units) | `use_amp: true` |

None of F2–F13 is wrong *for the lab rubric* — the baseline trains and generates. They are the places where a
production LLM code base does something different, which makes them good things to understand.

**Next:** the complete auto-generated list of every function and class → [10 Function index](10_function_index.md)
