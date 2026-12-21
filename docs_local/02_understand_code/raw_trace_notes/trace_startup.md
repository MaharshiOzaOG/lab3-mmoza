# Guide 2 · Phase A trace: STARTUP (standalone_inference.py → model + tokenizer ready)

For the assembler thread (C). Phase B (run: encode → generate → decode) is traced separately.

- **Scope:** `submission/standalone_inference.py` from line 1 until `load_runtime()` returns (L96) and `main()` hands the runtime to `generate_with_runtime()` (L173).
- **Paths:** all file paths are relative to `submission/`. `submission/src/` is byte-identical to the repo-root `src/` (`diff -rq` shows no difference), but at runtime **only `submission/src/` is used** (see A1).
- **How it was verified:** every line number was checked against commit `94d8221` (main). The real script was **executed** on CPU (torch 2.16, tokenizers 0.22.2 = the version pinned in `uv.lock`). A probe script then replayed the startup with instrumentation: it recorded the import order, printed the module tree, and counted parameters per module, buffers and state_dict keys. Every number below was printed by that probe, not computed by hand.
- **Shapes:** symbols first, then the values from `model_config.json` (V=8192, d=384, L=6, h=6, d_h=64, d_ff=1536, T_max=512).

---

## ⚠️ Headline finding: the committed repo cannot start as-is

`model_config.json` describes a **384-dim, 6-layer, 6-head, pre-norm** model (13,793,280 params), but the committed `best_model.pt` holds a **256-dim, 4-layer, 4-head, post-norm** model (5,256,704 params).
Running `python standalone_inference.py --prompt "x" --device cpu` crashes at **`standalone_inference.py:80`** (`model.load_state_dict(state_dict, strict=True)`):

```
RuntimeError: Error(s) in loading state_dict for TransformerLanguageModel:
  Missing key(s) in state_dict: "layers.4.self_attention.q_proj.weight", ... "layers.5...."
  size mismatch for token_embedding.weight: copying a param with shape torch.Size([8192, 256]) from checkpoint,
      the shape in current model is torch.Size([8192, 384]).
  size mismatch for pos_encoding.pe: ... [1, 512, 256] ... [1, 512, 384]
  ... (every weight)
```

Evidence:
- `best_model.pt` was committed 2026-04-12 (`95a017e "submission setup"`). `model_config.json` came 4 days later (`038d793`), and the checkpoint was never updated.
- The checkpoint carries its own config: `checkpoint["config"]["model_config"] = {d_model: 256, num_layers: 4, num_heads: 4, d_ff: 1024, norm_position: "post", ...}`, and `checkpoint_dir: "checkpoints/tiny"`.
- `lab3_submission_check/submission/output.json` reports `parameter_count: 13793280` and `artifact_size_bytes: 166991266`. That is exactly the 384-dim model, so the real 384-dim `best_model.pt` (~166 MB with optimizer state) existed locally but was **never committed**. It was probably kept out because GitHub rejects files over 100 MB.
- With the checkpoint's own config, everything works: strict load reports "All keys matched successfully", and greedy decoding of "Once upon a time," gives `"Once upon a time,, there was a little girl named Lily. She loved to play with her mom. One day,"`.

**For the guide:** trace the code path exactly as written (it is correct code). Show the crash as a red "road closed" sign at stop A13, and explain that the config file and the weights file must describe the *same* architecture. Shapes below use `model_config.json` (what the code builds). Where the committed checkpoint differs, it is noted in a "committed checkpoint" aside.

Second, quieter mismatch: the checkpoint was trained **post-norm** while the JSON says **pre-norm**. `norm_position` creates no parameters (A12.4), so even with matching sizes `strict=True` would **not** catch it. The model would load "successfully" and run the wrong forward branch.

---

## Highway overview (call order)

| Stop | Where on the highway | What happens | Feeds math checkpoint |
|---|---|---|---|
| A0 | L1–12 | stdlib + torch imports | none |
| A1 | L14–15 | `PACKAGE_DIR`, `sys.path.insert` | none |
| A2 | L17–19 | `from src...` imports trigger the **whole package import cascade** (22 modules) | all (defines the classes) |
| A3 | L229–230 → L165 | `__main__` guard → `main()` | none |
| A4 | L166 → L152–162 | `parse_args()` | sample (temperature/top_k/top_p/seed) |
| A5 | L167 → L22–26 | `maybe_set_seed(42)` | sample |
| A6 | L168 → L29–34 | `resolve_device("auto")` | none (placement) |
| A7 | L170 → L60–63 | `load_runtime(device)`: three artifact paths | none |
| A8 | L65 → `tokenizer/loading.py` | `load_tokenizer` → `ByteLevelBPETokenizer()` → `.load()` | **tokens** |
| A9 | L66 → `model/config.py` | `ModelConfig.load` → `from_dict` → dataclass `__init__` → `__post_init__` | every shape |
| A10 | L68–75 | `torch.load` checkpoint, pick `model_state_dict` | all weights |
| A11 | L77 → L52–57 | `maybe_strip_module_prefix` | none |
| A12 | L79 → `model/language_model.py:51` | **`TransformerLanguageModel(config)`**: the nested constructor tree | embedding, PE, QKV, attention, FFN, logits |
| A13 | L80 | `load_state_dict(strict=True)` ⛔ crashes on the committed files | all weights |
| A14 | L81 | `model.to(device)` | none |
| A15 | L82 | `model.eval()` | turns off dropout everywhere |
| A16 | L84–96 → L172–173 | runtime dict returned → Phase B starts | handoff |

Wall-clock on CPU (probe): imports **1.01 s** (mostly torch), tokenizer load 0.019 s, config 0.0001 s, `torch.load` 0.044 s, model construction 0.082 s (384 cfg), `load_state_dict` 0.003 s. **Imports dominate startup.**

---

## A0 · Script header (L1–12)

```python
#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, random, sys, time        # (L4–8, one per line in the file)
from pathlib import Path
from typing import Any
import torch
```
- **Why:** `from __future__ import annotations` (L2) makes hints like `int | None` (L37) and `dict[str, Any]` (L60) strings, so they never fail on older Pythons. `random` is imported only so `maybe_set_seed` can seed Python's RNG too.
- **Data:** none.

## A1 · Make the submission folder importable (L14–15)

```python
PACKAGE_DIR = Path(__file__).resolve().parent      # → .../submission
sys.path.insert(0, str(PACKAGE_DIR))
```
- **Why:** the submission has to run from any working directory as a self-contained folder. Putting `submission/` at **position 0** of `sys.path` makes `import src` resolve to `submission/src/`, even if you run from the repo root, where a different `src/` also exists (today it is an identical copy, so a wrong resolution would be silent).
- `PACKAGE_DIR` is reused later for the artifact paths (L61–63) and for `total_artifact_size_bytes` (L46).
- **Data:** `Path` → `sys.path` mutated.

## A2 · The import cascade (L17–19), the biggest hidden detour

```python
from src.model.config import ModelConfig                  # L17
from src.model.language_model import TransformerLanguageModel   # L18
from src.tokenizer.loading import load_tokenizer          # L19
```
Line 17 looks like it imports one small dataclass. But Python must first import every **parent package**, and `src/__init__.py` eagerly imports four sub-packages. Actual order recorded by a `sys.meta_path` hook:

```
src                                   ← src/__init__.py
 ├─ src.model                         ← src/__init__.py:9   from .model import TransformerLanguageModel, ModelConfig
 │   ├─ src.model.config              ← model/__init__.py:7
 │   └─ src.model.language_model      ← model/__init__.py:8
 │       └─ src.components            ← language_model.py:23  from ..components import (...)
 │           ├─ .activation           ← components/__init__.py:7
 │           ├─ .attention            ← :8
 │           ├─ .feedforward          ← :15  (its own `from .activation import get_activation` is a cache hit)
 │           ├─ .normalization        ← :21
 │           ├─ .positional           ← :22
 │           └─ .transformer          ← :27  (imports .attention/.feedforward/.normalization, all cache hits)
 ├─ src.tokenizer                     ← src/__init__.py:10  from .tokenizer import BPETokenizer, CharacterTokenizer
 │   ├─ .base                         ← tokenizer/__init__.py:7
 │   ├─ .bpe                          ← :8   (imports tqdm at bpe.py:15)
 │   ├─ .byte_bpe                     ← :9   (imports HF `tokenizers` at byte_bpe.py:14–15)
 │   └─ .loading                      ← :10
 ├─ src.training                      ← src/__init__.py:11  from .training import Trainer
 │   ├─ .trainer                      ← training/__init__.py:7 (imports torch.amp, DataLoader, tqdm; trainer.py:14–21)
 │   ├─ .loss                         ← :8
 │   └─ .scheduler                    ← :16
 └─ src.generation                    ← src/__init__.py:12  from .generation import TextGenerator
     └─ .generator                    ← generation/__init__.py:7
```
After that, L17 just reads `src.model.config.ModelConfig` from `sys.modules`. **L18 and L19 are pure cache hits:** their modules were already loaded by `src/__init__.py`.

| `__init__.py` | Re-exports (`__all__`) | Why the import path resolves |
|---|---|---|
| `src/__init__.py` L9–12 | `TransformerLanguageModel, ModelConfig, BPETokenizer, CharacterTokenizer, Trainer, TextGenerator` | convenience API (`from src import ModelConfig`). Side effect: everything gets imported. |
| `src/model/__init__.py` L7–8 | `ModelConfig, TransformerLanguageModel, get_small/medium/large_config, get_experiment_configs` | standalone uses the full path `src.model.config`, so the re-export is not needed, but the package `__init__` still runs |
| `src/components/__init__.py` L7–27 | 23 names (activations, attention, FFNs, norms, positional, layers) | `language_model.py:23` imports **from the package**, not from the files, so it needs these re-exports: `SinusoidalPositionalEncoding`, `TransformerDecoderLayer`, `create_causal_mask`, `create_padding_mask`, `LearnedPositionalEmbedding`, `RotaryPositionalEmbedding`. Later `LayerNorm`/`RMSNorm` come in through a **local import** inside the constructor (language_model.py:95/98). |
| `src/tokenizer/__init__.py` L7–10 | `BaseTokenizer, CharacterTokenizer, BPETokenizer, ByteLevelBPETokenizer, create_hf_bpe_tokenizer, detect_tokenizer_type, load_tokenizer` | standalone imports `src.tokenizer.loading` directly. `loading.py:7–9` imports all three tokenizer classes, because it decides at runtime which one to build. |
| `src/training/__init__.py` | Trainer, losses, schedulers | **not needed for inference**. It is loaded only because `src/__init__.py:11` asks for `Trainer`. |
| `src/generation/__init__.py` L7 | `TextGenerator, BeamSearchGenerator` | **not needed**. The standalone script uses `model.generate()`, not `TextGenerator`. |

- **Not imported:** `src.data` (no `__init__` asks for it).
- **Third-party libraries loaded as a result:** `torch`, `tokenizers`, `tqdm`, `numpy` (through torch). `matplotlib` is **not** loaded, because every matplotlib import is inside a function body.
- **Why the step exists:** these lines make the classes available. The cascade itself is a side effect of the convenience `src/__init__.py`.
- **Data in → out:** none → class objects in `sys.modules` (22 `src.*` modules).
- **Bugs / costs here:**
  - Inference hard-depends on `tqdm` and on the training/generation code only because of `src/__init__.py`. An error in `trainer.py` would break inference.
  - **Dependency trap (hit while verifying):** with the current `tokenizers` 1.0.0, `byte_bpe.py:15` fails (`ImportError: cannot import name 'trainers' from 'tokenizers'`), so the script dies at L17 before running a single line of `main()`. It works with `tokenizers==0.22.2`, the version pinned in `uv.lock`. Only the lock file protects you.
- **Placeholder:** a lean inference entry could import the files directly (or make `src/__init__.py` lazy) so training code is never loaded.

## A3 · Entry (L229–230 → L165)

```python
if __name__ == "__main__":
    raise SystemExit(main())
```
- **Why:** the import cascade (A2) runs at module load. `main()` runs only when the file is executed, not when it is imported (e.g. by `scripts/validate_submission_inference.py`). `SystemExit(main())` turns the returned `0` into the process exit code.

## A4 · `parse_args()` (L166 → L152–162)

| flag | type | default | used where |
|---|---|---|---|
| `--prompt` | str | **required** | Phase B encode |
| `--max_new_tokens` | int | 64 | generate loop count |
| `--device` | str | `"auto"` | A6 |
| `--temperature` | float | 1.0 | sampling |
| `--top_k` | int | 0 (off) | sampling |
| `--top_p` | float | 1.0 (off) | sampling (⚠ ignored, see Phase B) |
| `--seed` | int | 42 | A5 and again in Phase B (L108) |
| `--output_json` | str | None | write result file |

- **Why:** this is the single place the user controls the run. Model shape is **not** a CLI flag. It comes only from `model_config.json` (A9).
- **Data:** `sys.argv` → `argparse.Namespace`.
- **Feeds:** the *sample* checkpoint (temperature, top-k, top-p, seed).
- Heads-up for Phase B: with all defaults, L119 computes `do_sample = False`, so the default run is **greedy**, and `seed` does not matter.

## A5 · `maybe_set_seed(args.seed)` (L167 → L22–26)

```python
random.seed(seed); torch.manual_seed(seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
```
- **Why:** reproducibility. The same seed gives the same sampled tokens.
- **Called twice:** here (L167) and again at the start of `generate_with_runtime` (L108). The second call matters: between them, the model constructor (A12) **consumes random numbers** (each `nn.Linear`/`nn.Embedding` draws its initial weights). Re-seeding right before generation makes sampling independent of how many random draws construction took. So the result does not change if you change `num_layers`, for example.
- **Data:** int → global RNG state (Python + torch CPU + all CUDA devices).

## A6 · `resolve_device(args.device)` (L168 → L29–34)

- `"auto"` → `"cuda"` if `torch.cuda.is_available()` else `"cpu"`. Any other string is passed through unchanged (`"cpu"`, `"cuda:1"`, `"mps"`).
- **Why:** one string decides where the weights live (A10, A14) and where the input tensor is created (Phase B L115). They **must** match, or the first matmul fails.
- **Data:** str → str.
- **Gap:** no automatic Apple `mps` detection.

## A7 · `load_runtime(device)` opens (L170 → L60–63)

```python
tokenizer_path  = PACKAGE_DIR / "tokenizer.json"
checkpoint_path = PACKAGE_DIR / "best_model.pt"
config_path     = PACKAGE_DIR / "model_config.json"
```
- **Why:** this is the three-file contract of the submission. Vocabulary + merges (tokenizer), architecture (config) and learned numbers (checkpoint) are stored separately and **must agree** (see headline finding). Nothing in the code checks that they agree.

## A8 · `load_tokenizer(...)` (L65 → `tokenizer/loading.py:29–41`)

Call chain: `standalone_inference.py:65` → `loading.py:29 load_tokenizer` → `loading.py:31 detect_tokenizer_type` (L12–26) → `loading.py:36 ByteLevelBPETokenizer()` → `loading.py:40 tokenizer.load(path)` → `byte_bpe.py:121–123` → `byte_bpe.py:46–60 _sync_from_tokenizer`.

**A8.1 `detect_tokenizer_type` (loading.py:12–26)**. It opens the JSON once to sniff the format:
```python
if "char_to_id" in data:                     return "char"
if data["model"]["type"] == "BPE" and data["pre_tokenizer"]["type"] == "ByteLevel":
                                             return "byte_bpe"     # ← our file
if "token_to_id" in data or "merges" in data: return "bpe"
```
`submission/tokenizer.json` is a Hugging Face `tokenizers` file: `model.type="BPE"`, `pre_tokenizer.type="ByteLevel"` (add_prefix_space=False), `decoder.type="ByteLevel"`, 8192 vocab entries, 7932 merges, `added_tokens`: `<PAD>`=0, `<BOS>`=1, `<EOS>`=2, `<UNK>`=3. → returns `"byte_bpe"`.
- **Why:** the lab has three tokenizer implementations with three file formats. One loader picks the right class, so the script never has to know which one was trained.
- **Cost:** the JSON (554 KB) is parsed twice, once here and once by `Tokenizer.from_file`.

**A8.2 Constructor `ByteLevelBPETokenizer()` (byte_bpe.py:25–29)**, which first runs `BaseTokenizer.__init__` (base.py:22–25):

| attribute | set at | value after constructor | value after `.load()` |
|---|---|---|---|
| `self.vocab` | base.py:23 | `{}` | **same dict object** as `token_to_id` (byte_bpe.py:53) |
| `self.inverse_vocab` | base.py:24 | `{}` | same as `id_to_token` (byte_bpe.py:54) |
| `self.special_tokens` | base.py:25 | `{}` | `{pad:0, bos:1, eos:2, unk:3}` (byte_bpe.py:55–60) |
| `self.tokenizer` | byte_bpe.py:27 | `None` | HF `tokenizers.Tokenizer` (byte_bpe.py:122) |
| `self.token_to_id` | byte_bpe.py:28 | `{}` | 8192 entries `str → int` |
| `self.id_to_token` | byte_bpe.py:29 | `{}` | 8192 entries `int → str` |

- The constructor only creates **empty slots**. All real content arrives in `.load()`. This is a two-phase build: construct, then load.

**A8.3 `.load(path)` (byte_bpe.py:121–123)** → `Tokenizer.from_file(path)` (Rust HF library: vocab, merges, ByteLevel pre-tokenizer + decoder) → `_sync_from_tokenizer()` (L46–60). It copies the vocab into Python dicts and resolves special-token ids with `_find_token_id` (L31–44). That helper tries several names, e.g. `"<BOS>"`, then `"<|im_start|>"`, then `"<s>"`, then a default. This is how the wrapper can also load other people's tokenizers, such as MiniMind's.
- **Properties used later (base.py:87–110):** `vocab_size` → `len(self.vocab)` = **8192**, plus `bos_token_id`=1, `eos_token_id`=2, `pad_token_id`=0.
- **Data in → out:** path str → `ByteLevelBPETokenizer` object (vocab 8192).
- **Feeds:** the **tokens** checkpoint.
- **Cross-file consistency (not checked by code):** the tokenizer's vocab size (8192) must equal `config.vocab_size` (8192), or `nn.Embedding` (A12.2) would get ids that are out of range. Special ids come from **two sources**: the tokenizer gets them from `tokenizer.json`, the model gets them from `model_config.json` (`pad/bos/eos = 0/1/2`). They agree today only by convention.
- **Heads-up for Phase B (verified):** `encode("Once upon a time,", add_special_tokens=True)` → `[1, 428, 444, 262, 396, 15, 2]` = `<BOS> Once Ġupon Ġa Ġtime , <EOS>`. The prompt **ends with `<EOS>`** (byte_bpe.py:99), so the model is asked to continue *after an end-of-sequence token*. This probably causes the doubled comma in the output (`"time,,"`).
- **Placeholder:** chat template / SFT formatting (`src/data/sft_dataset.py:format_sft_prompt`) is not used here.

## A9 · `ModelConfig.load(config_path)` (L66 → `model/config.py`)

Call chain: `standalone_inference.py:66` → `config.py:164–171 load` (reads JSON) → `config.py:152–155 from_dict` → `cls(**config_dict)` = the **dataclass-generated `__init__`** (from the `@dataclass` decorator at config.py:12; fields at L54–84) → `config.py:86–120 __post_init__`.

- **The constructor:** `@dataclass` writes `__init__` for you. Each JSON key becomes a keyword argument. A key missing from the JSON falls back to the class default, and an **unknown key raises `TypeError`**.
- **`__post_init__` checks (L86–120):** `d_model % num_heads == 0` (384 % 6 = 0 ✓). The GQA branch (L93–99) is skipped because `attention_type="mha"`. Then come whitelist checks for attention_type, pos_encoding_type, norm_type, norm_position, ffn_type. **`activation` is not validated here.** A bad value only fails later, inside `get_activation` (A12.4c).
- **Derived property:** `head_dim = d_model // num_heads` = 64 (L122–125). Note: nothing on the startup path reads `config.head_dim`, because `MultiHeadAttention` computes its own (attention.py:120).
- **Data in → out:** path → `ModelConfig` dataclass instance.

**Config field index: default vs. JSON vs. where it is read during startup**

| field | class default (L55–84) | `model_config.json` | ckpt's own config | read at (startup) | effect |
|---|---|---|---|---|---|
| `vocab_size` | 8000 | **8192** | 8192 | language_model.py:58, :104 | embedding rows; lm_head outputs |
| `d_model` | 512 | **384** | 256 | lm.py:58, 63, 77, 96, 104 → every sub-constructor | width of everything |
| `max_seq_len` | 512 | 512 | 512 | lm.py:63 (`max_len=`) | PE table rows (1, 512, d). **This is the hard context limit.** |
| `num_layers` | 6 | 6 | 4 | lm.py:89 `range(config.num_layers)` | number of decoder blocks |
| `num_heads` | 8 | **6** | 4 | lm.py:78 → attention.py:119–120 | heads; d_h = 384/6 = 64 |
| `d_ff` | 2048 | **1536** | 1024 | lm.py:79 → feedforward.py:56, 59 | FFN hidden width (4×d) |
| `dropout` | 0.1 | 0.1 | 0.1 | lm.py:63, 80 → 5 Dropout sites per path | off after `eval()` |
| `attention_type` | "mha" | "mha" | "mha" | lm.py:84 → transformer.py:216 | picks MHA (GQA → `None`, placeholder) |
| `num_kv_heads` | None | null | None | lm.py:85 → transformer.py:219–220 | unused for MHA |
| `pos_encoding_type` | "sinusoidal" | "sinusoidal" | "sinusoidal" | lm.py:62 (+ forward lm.py:163, 196) | builds `SinusoidalPositionalEncoding` |
| `norm_type` | "layernorm" | "layernorm" | "layernorm" | lm.py:82 → transformer.py:237; lm.py:94 | LayerNorm modules |
| `norm_position` | "pre" | **"pre"** | **"post"** ⚠ | lm.py:83 → transformer.py:212 (`self.norm_position`) | **no parameters**, only picks the forward branch (transformer.py:277 vs 300) |
| `ffn_type` | "standard" | "standard" | "standard" | lm.py:86 → feedforward.py:329 | `PositionWiseFeedForward` |
| `activation` | **"relu"** | **"gelu"** | "gelu" | lm.py:81 → feedforward.py:63 → activation.py:173 | GELU(tanh). The JSON overrides the class default. |
| `num_experts` | 8 | 8 | 8 | **never read**. `create_ffn` is not passed it (transformer.py:233) | dead field |
| `top_k_experts` | 2 | 2 | 2 | **never read** | dead field |
| `pad_token_id` | 0 | 0 | 0 | lm.py:58 `padding_idx=` (+ forward lm.py:178 only if a mask is given) | embedding row 0 |
| `bos_token_id` | 1 | 1 | 1 | **never read by the model** (the tokenizer has its own) | none |
| `eos_token_id` | 2 | 2 | 2 | Phase B `generate` stop check (lm.py:293) | stop condition |
| `tie_word_embeddings` | True | true | True | lm.py:109 | lm_head shares embedding matrix |

## A10 · `torch.load(checkpoint_path, map_location=device)` (L68–75)

```python
checkpoint = torch.load(checkpoint_path, map_location=device)
if "model_state_dict" in checkpoint:   state_dict = checkpoint["model_state_dict"]   # ← taken
elif "state_dict" in checkpoint:       state_dict = checkpoint["state_dict"]
else:                                   state_dict = checkpoint
```
What is inside the committed `best_model.pt` (63.7 MB zip, written by the Trainer):

| key | content | size |
|---|---|---|
| `model_state_dict` | 69 tensors (67 params + `pos_encoding.pe` buffer + duplicate `lm_head.weight` key sharing storage with `token_embedding.weight`) | ~21 MB unique |
| `optimizer_state_dict` | AdamW `exp_avg` + `exp_avg_sq` per param (lr 0, betas 0.9/0.999, wd 0.01) | **42.1 MB, loaded then thrown away** |
| `scheduler_state_dict` | `{current_step: 3017}` | none |
| `epoch`, `global_step`, `best_val_loss` | 0, 3017, 4.426 | none |
| `config` | trainer config + `model_config` (256-dim post-norm, see headline) | none |

- **Why the if/elif/else:** it accepts three checkpoint styles: the lab Trainer's (`model_state_dict`), a generic `state_dict` wrapper, and a bare `model.state_dict()`.
- **`map_location=device`:** tensors are placed directly on the target device. Since torch 2.6 `torch.load` defaults to `weights_only=True`. This file loads anyway, because it contains only tensors, dicts, numbers and strings (verified).
- **Cost:** two thirds of the file is optimizer state that inference never uses. Saving `model_state_dict` alone would make the artifact ~3× smaller (`artifact_size_bytes` is a reported metric in L207).
- **Data:** file → `dict[str, Tensor]` on `device`.

## A11 · `maybe_strip_module_prefix(state_dict)` (L77 → L52–57)

- If **every** key starts with `"module."`, it strips that prefix. That is the case for checkpoints saved from a model wrapped in `nn.DataParallel`/`DistributedDataParallel`.
- Here no key does, so the dict is returned unchanged.
- **Why:** without this, multi-GPU checkpoints would fail strict loading with "unexpected key module.token_embedding.weight".

## A12 · `TransformerLanguageModel(model_config)` (L79 → `model/language_model.py:51–114`)

This is the constructor that **builds every attribute Phase B uses**. The order below is the real execution order. Shapes use the JSON config (d=384, h=6, d_h=64, d_ff=1536, L=6, V=8192, T_max=512).

```
TransformerLanguageModel.__init__                      language_model.py:51
├─ super().__init__()  (nn.Module bookkeeping)          :52
├─ self.config = config                                 :53   ← every forward/generate reads self.config.*
├─ A12.2 self.token_embedding = nn.Embedding(V, d, padding_idx=pad)      :58
├─ A12.3 self.pos_encoding = SinusoidalPositionalEncoding(d, T_max, p)   :62–63  → positional.py:44–76
├─ A12.4 self.layers = nn.ModuleList([TransformerDecoderLayer(...) ×L])  :74–90  → transformer.py:196–250
│        └─ each layer:
│           ├─ self.self_attention = MultiHeadAttention(d, h, p)         transformer.py:217 → attention.py:114–136
│           │   ├─ q_proj, k_proj, v_proj, out_proj = nn.Linear(d, d)    attention.py:125–131
│           │   ├─ attention = ScaledDotProductAttention(p)              attention.py:134 → :38–40
│           │   │    └─ dropout = nn.Dropout(p)                          attention.py:40
│           │   └─ dropout = nn.Dropout(p)                               attention.py:136  (never used in forward)
│           ├─ self.ffn = create_ffn("standard", d, d_ff, p, "gelu")     transformer.py:233 → feedforward.py:305–342
│           │   └─ PositionWiseFeedForward(d, d_ff, p, "gelu")           feedforward.py:330 → :45–65
│           │       ├─ linear1 = nn.Linear(d, d_ff)                      :56
│           │       ├─ linear2 = nn.Linear(d_ff, d)                      :59
│           │       ├─ activation = get_activation("gelu") → GELU("tanh") :63 → activation.py:173–200 → :74–76
│           │       └─ dropout = nn.Dropout(p)                           :65
│           ├─ self.norm1 = LayerNorm(d)                                 transformer.py:238 → normalization.py:46–64
│           ├─ (norm2 NOT created: use_cross_attention=False)            transformer.py:239–240
│           ├─ self.norm3 = LayerNorm(d)                                 transformer.py:241
│           └─ self.dropout = nn.Dropout(p)                              transformer.py:250
├─ A12.5 self.final_norm = LayerNorm(d)   (local import)                 :94–96
├─ A12.6 self.lm_head = nn.Linear(d, V, bias=False)                      :104
├─ A12.7 self.lm_head.weight = self.token_embedding.weight   (tie)       :109–111
└─ A12.8 self.apply(self._init_weights)   → no-op (all `pass`)           :114 → :116–133
```

### A12.2 Token embedding (language_model.py:58)
```python
self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
```
- **Builds:** `token_embedding.weight` **(8192, 384)** = 3,145,728 params. PyTorch initialises it N(0,1) and zeroes row `padding_idx=0`.
- **Config:** `vocab_size` → rows, `d_model` → columns, `pad_token_id` → which row is the padding row.
- **Why:** this is the lookup table that turns a token id into a learnable vector.
- **Feeds:** **embedding** checkpoint (E ∈ ℝ^{V×d}; x_t = E[id_t]).
- **Nuance (verified):** after loading, row 0 is **not** zero (norm 0.20). `padding_idx` only blocks gradients from the *lookup*, but the same matrix is also the tied `lm_head` (A12.7), so training updates row 0 through the output side.

### A12.3 Positional encoding (language_model.py:62–70 → positional.py:44–76)
```python
if config.pos_encoding_type == "sinusoidal":
    self.pos_encoding = SinusoidalPositionalEncoding(d_model=config.d_model, max_len=config.max_seq_len, dropout=config.dropout)
elif config.pos_encoding_type == "rope":    self.pos_encoding = None   # placeholder
elif config.pos_encoding_type == "learned": self.pos_encoding = None   # placeholder
```
Inside `SinusoidalPositionalEncoding.__init__`:
| line | code | shape |
|---|---|---|
| positional.py:46 | `self.dropout = nn.Dropout(p=0.1)` | none |
| :47 | `self.d_model = 384` | none |
| :50 | `pe = torch.zeros(max_len, d_model)` | (512, 384) |
| :54 | `position = torch.arange(max_len).unsqueeze(1)` | (512, 1) |
| :60 | `div_term = exp(arange(0, d, 2) * -(ln 10000 / d))` = 10000^(−2i/d) | (192,) |
| :65 | `pe[:, 0::2] = sin(position * div_term)` | even cols |
| :70 | `pe[:, 1::2] = cos(position * div_term)` | odd cols |
| :73 | `pe = pe.unsqueeze(0)` | **(1, 512, 384)** |
| :76 | `self.register_buffer("pe", pe)` | buffer, **not** a parameter |

- **Why precompute:** the table is computed once at construction, so forward only slices `pe[:, :T]` and adds it. The leading 1 lets it broadcast over the batch.
- **Why a buffer:** it moves with `.to(device)` and is saved in `state_dict`, but the optimizer never touches it. Consequence: `pos_encoding.pe` is a **state_dict key** (69th key), so strict loading also checks its shape. And the loaded values **overwrite** the freshly computed table (max difference 1.5e−5, float noise from the training machine).
- **Config:** `d_model` → columns, `max_seq_len` → rows, `dropout` → p.
- **Feeds:** **PE** checkpoint (PE(pos,2i)=sin(pos/10000^{2i/d}), PE(pos,2i+1)=cos(...)).
- **Bug it sets up (verified):** `max_seq_len=512` is a hard wall. Phase B `generate` never crops the input, so once prompt + generated tokens exceed 512, `x + self.pe[:, :513]` fails with `RuntimeError: The size of tensor a (513) must match the size of tensor b (512) at non-singleton dimension 1` (positional.py:91).
- **Placeholders:** `RotaryPositionalEmbedding` (positional.py:96–228) and `LearnedPositionalEmbedding` (:231–273) exist as classes, but their bodies are `None` TODOs and the model never constructs them (lm.py:66, 68). With `"learned"`, forward would crash calling `None(x)` (lm.py:166). With `"rope"`, the forward hook at lm.py:196–201 is a `pass`, so the model would silently have **no position information at all**.

### A12.4 Decoder stack (language_model.py:74–90 → transformer.py:196–250), built 6 times
```python
self.layers = nn.ModuleList([
    TransformerDecoderLayer(d_model=config.d_model, num_heads=config.num_heads, d_ff=config.d_ff,
        dropout=config.dropout, activation=config.activation, norm_type=config.norm_type,
        norm_position=config.norm_position, attention_type=config.attention_type,
        num_kv_heads=config.num_kv_heads, ffn_type=config.ffn_type, use_cross_attention=False)
    for _ in range(config.num_layers)])
```
- **Why `nn.ModuleList` (not a Python list):** it registers each layer as a submodule, so its parameters appear in `model.parameters()`, get moved by `.to()`, switched by `.eval()`, and saved under keys `layers.0.…`–`layers.5.…`. A plain list would make them invisible to all of these.
- **Six independent layers:** the comprehension calls the constructor 6 times, so every layer has its **own** weights (not shared).
- `num_layers` from config is the only thing deciding the count, which is why a 4-layer checkpoint reports `Missing key(s) ... layers.4.*, layers.5.*`.

**Inside one `TransformerDecoderLayer.__init__` (transformer.py:196–250):**
- :210 `super().__init__()`; :211 `self.d_model = 384`; :212 `self.norm_position = "pre"` (read in forward :277); :213 `self.use_cross_attention = False`.

**A12.4a Self-attention (transformer.py:216–223 → attention.py:114–136)**
```python
if attention_type == "mha":   self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
elif attention_type == "gqa": self.self_attention = None   # placeholder
```
`MultiHeadAttention.__init__`:
| line | attribute | shape / value | config field |
|---|---|---|---|
| attention.py:116 | `assert d_model % num_heads == 0` | 384 % 6 = 0 | d_model, num_heads |
| :118–120 | `d_model=384, num_heads=6, head_dim=64` | none | d_model, num_heads |
| :125 | `q_proj = nn.Linear(384, 384)` | W (384,384) + b (384) | d_model |
| :126 | `k_proj = nn.Linear(384, 384)` | same | d_model |
| :127 | `v_proj = nn.Linear(384, 384)` | same | d_model |
| :131 | `out_proj = nn.Linear(384, 384)` | same | d_model |
| :134 | `attention = ScaledDotProductAttention(0.1)` → :38–40 builds only `self.dropout` | no params | dropout |
| :136 | `dropout = nn.Dropout(0.1)` | **never used** in `forward` (:181–227) | dropout |

- Params per MHA: 4 × (384·384 + 384) = **591,360**.
- **Why one 384→384 projection instead of 6 small ones:** each projection computes all 6 heads at once. The 384 outputs are later *viewed* as 6×64 (`_split_heads`, attention.py:138–158). So per-head W_Q^{(i)} are just column blocks of one matrix.
- **Why biases:** `nn.Linear` defaults to `bias=True`, so the attention has biases (GPT-2 style). `lm_head` explicitly disables them.
- **Feeds:** **QKV** (Q=XW_Q+b_Q, …) and **attention** (softmax(QKᵀ/√64 + mask)V, then W_O).
- **Placeholders:** `GroupedQueryAttention` (attention.py:230–382) is a class whose projections are `None`. The layer would set `self_attention=None` for `"gqa"` (transformer.py:221), and `__post_init__` would happily accept `gqa`, so the crash only appears at the first forward. Cross-attention (transformer.py:226–230) is not built for a decoder-only model.

**A12.4b Feed-forward (transformer.py:233 → feedforward.py:305–342 → :45–65)**
```python
self.ffn = create_ffn(ffn_type=ffn_type, d_model=d_model, d_ff=d_ff, dropout=dropout, activation=activation)
# create_ffn: if ffn_type == "standard": return PositionWiseFeedForward(d_model, d_ff, dropout, activation)
```
| line | attribute | shape | config |
|---|---|---|---|
| feedforward.py:56 | `linear1 = nn.Linear(384, 1536)` | W (1536,384) + b (1536) = 591,360 | d_model, d_ff |
| :59 | `linear2 = nn.Linear(1536, 384)` | W (384,1536) + b (384) = 590,208 | d_ff, d_model |
| :63 | `activation = get_activation("gelu")` | `GELU(approximate="tanh")` | activation |
| :65 | `dropout = nn.Dropout(0.1)` | none | dropout |

- FFN params: **1,181,568** (two thirds of each layer).
- **Why a factory (`create_ffn`):** the layer does not need to know FFN variants. Config string in, module out.
- **Why expand to d_ff=4d and back:** the hidden layer gives the per-token non-linear "memory". Attention mixes tokens, the FFN transforms each token independently.
- **A12.4c `get_activation` (activation.py:173–200):** it builds a dict of **all five** activation modules (`ReLU, GELU, SiLU, SiLU, GLU`) on every call, then returns the one named. That is 6 layers × 5 throwaway objects (harmless but wasteful). This is also where an invalid `activation` string finally raises a `ValueError` (activation.py:196–199). `GELU.__init__` (:74–76) stores `approximate="tanh"`. The forward then uses the tanh approximation 0.5x(1+tanh(√(2/π)(x+0.044715x³))), not the exact erf form. That is fine because training used the same function.
- **Feeds:** **FFN** checkpoint.
- **Placeholders:** `"glu"/"swiglu"/"geglu"/"moe"` all `return None` (feedforward.py:331–340). `GLUFeedForward` and `MixtureOfExperts` are skeletons. Even if MoE were implemented, `config.num_experts`/`top_k_experts` are **never passed** into `create_ffn` (transformer.py:233), so they would silently use the function defaults.

**A12.4d Norms (transformer.py:237–248 → normalization.py:46–64)**
```python
if norm_type == "layernorm":
    self.norm1 = LayerNorm(d_model)          # before attention (pre-norm)
    if use_cross_attention: self.norm2 = None
    self.norm3 = LayerNorm(d_model)          # before FFN
```
`LayerNorm.__init__`: `normalized_shape=384`, `eps=1e-5`, `elementwise_affine=True` → `weight = ones(384)` (γ, :60), `bias = zeros(384)` (β, :64). That is 768 params each.
- **Why the names skip 2:** `norm2` is reserved for cross-attention. Decoder-only never creates it, so the state_dict has `norm1` and `norm3` only. These names are baked into the checkpoint keys.
- **Why the lab's own LayerNorm (not `nn.LayerNorm`):** same math, but it is visible code. Its `extra_repr` (:100–102) is why `print(model)` shows `LayerNorm(384, eps=1e-05, elementwise_affine=True)`.
- **Placeholder:** `RMSNorm` is **fully implemented** (normalization.py:105–174), but the layer constructor sets `norm1 = norm3 = None` for `"rmsnorm"` (transformer.py:242–246). So the class works but is not wired in.
- `norm_position` builds nothing. It only selects the forward branch (transformer.py:277 pre vs :300 post).

**A12.4e Residual dropout (transformer.py:250):** `self.dropout = nn.Dropout(0.1)`. Applied to the attention and FFN outputs before each residual add (:283, :298).

Per layer total: 591,360 + 1,181,568 + 768 + 768 = **1,774,464**. × 6 = **10,646,784**.

### A12.5 Final norm (language_model.py:94–99)
```python
if config.norm_type == "layernorm":
    from ..components import LayerNorm       # local import (already in sys.modules → cache hit)
    self.final_norm = LayerNorm(config.d_model)
elif config.norm_type == "rmsnorm":
    from ..components import RMSNorm
    self.final_norm = None                    # placeholder
```
- **Builds:** γ, β (384) = 768 params.
- **Why:** with pre-norm, the residual stream is never normalized inside the blocks, so a last LayerNorm is applied before projecting to the vocabulary.
- **Feeds:** **logits** (input side).

### A12.6 LM head (language_model.py:104)
`self.lm_head = nn.Linear(384, 8192, bias=False)` creates weight (8192, 384), with no bias.
- **Feeds:** **logits**: z = h · W_outᵀ, where W_out is (V, d).

### A12.7 Weight tying (language_model.py:109–111)
```python
if config.tie_word_embeddings:
    self.lm_head.weight = self.token_embedding.weight
```
- **What it does:** replaces lm_head's freshly created `Parameter` with **the same `Parameter` object** as the embedding (verified `m.lm_head.weight is m.token_embedding.weight → True`).
- **Why:** reading a token (id → vector) and writing a token (vector → score per id) use one matrix. It saves 3.1 M params (≈23% of the model) and usually helps small models.
- **Consequences visible later:**
  - `model.parameters()` yields it **once**: 99 unique parameter tensors. But `state_dict()` lists it **twice** (`token_embedding.weight` and `lm_head.weight`). Together with the `pe` buffer that makes **101 keys** for the JSON config (69 for the committed checkpoint).
  - `count_parameters` (L37–40) therefore reports **13,793,280**, not 16.9 M.
  - In the checkpoint both keys point to the same storage, and `load_state_dict` copies the same numbers into the one shared tensor twice.
- **Feeds:** **embedding** and **logits** at once. Guide 1 should show the same matrix E at both ends.

### A12.8 `self.apply(self._init_weights)` (language_model.py:114 → :116–133)
- `apply` walks every submodule recursively and calls `_init_weights` on each.
- **Every branch is `pass` (STUDENT TODO left empty)**, so nothing is re-initialised. Weights keep PyTorch's defaults (Linear: Kaiming-uniform; Embedding: N(0,1)).
- **Doesn't matter for inference:** A13 overwrites every parameter.
- **Does matter for training:** the intended GPT-style N(0, 0.02) init never happened. This is worth a note in the later training lane.

**Constructor result (verified by probe):**
| child | params |
|---|---|
| token_embedding | 3,145,728 |
| pos_encoding | 0 (+ buffer `pe` (1,512,384)) |
| layers (6 × 1,774,464) | 10,646,784 |
| final_norm | 768 |
| lm_head | 3,145,728 (**same tensor** as token_embedding) |
| **unique total** | **13,793,280** |

Committed-checkpoint model for comparison (d=256, L=4, h=4, d_ff=1024): layer 789,760; total **5,256,704**.
Dropout modules: 1 (PE) + 4 per layer × 6 = **25**, all with p=0.1. `model.training == True` right after construction.

## A13 · `model.load_state_dict(state_dict, strict=True)` (L80) ⛔

- **What it does:** for every key in the model's `state_dict()`, it finds the same key in the checkpoint and copies the numbers into the existing tensor (`param.copy_(...)`). The keys are the attribute paths built in A12, e.g. `layers.3.self_attention.q_proj.weight`.
- **`strict=True`:** every key must exist on both sides **and** every shape must match. Otherwise it raises `RuntimeError`.
- **Why strict:** it is a guard against silently running a half-random model, which is exactly what it catches here.
- **Device note:** the checkpoint tensors are on `device` (A10), while the model parameters are still on CPU (A12 builds on CPU). `copy_` works across devices, so on CUDA the weights travel GPU→CPU here and back CPU→GPU in A14. That is harmless but a wasted round trip. Building the model and then moving it before loading, or loading with `map_location="cpu"`, avoids it.

**Key → attribute → constructor → config (the "already built for you" map):**
| state_dict key | built at | shape (JSON cfg) | committed ckpt shape | set by |
|---|---|---|---|---|
| `token_embedding.weight` | lm.py:58 | (8192, 384) | (8192, 256) | vocab_size, d_model |
| `pos_encoding.pe` (buffer) | positional.py:76 | (1, 512, 384) | (1, 512, 256) | max_seq_len, d_model |
| `layers.{i}.self_attention.{q,k,v,out}_proj.weight` | attention.py:125–131 | (384, 384) | (256, 256) | d_model |
| `layers.{i}.self_attention.{q,k,v,out}_proj.bias` | same | (384,) | (256,) | d_model |
| `layers.{i}.ffn.linear1.weight` / `.bias` | feedforward.py:56 | (1536, 384) / (1536,) | (1024, 256) / (1024,) | d_ff, d_model |
| `layers.{i}.ffn.linear2.weight` / `.bias` | feedforward.py:59 | (384, 1536) / (384,) | (256, 1024) / (256,) | d_model, d_ff |
| `layers.{i}.norm1.weight` / `.bias` | normalization.py:60/64 via transformer.py:238 | (384,) | (256,) | d_model |
| `layers.{i}.norm3.weight` / `.bias` | via transformer.py:241 | (384,) | (256,) | d_model |
| `final_norm.weight` / `.bias` | lm.py:96 | (384,) | (256,) | d_model |
| `lm_head.weight` (tied) | lm.py:104 / 111 | (8192, 384) | (8192, 256) | vocab_size, d_model |
`i` ranges over `range(num_layers)`: 0–5 for the JSON config, 0–3 in the committed checkpoint.

- **What's NOT in the state_dict (so strict can't check it):** `norm_position`, `activation`, `dropout`, `eps`, `head_dim`/`num_heads` (the head split is a `view`; for example 384 = 6×64 = 4×96 have identical weight shapes, so a wrong `num_heads` would also load "successfully" and give garbage).
- **Data:** dict of tensors → model parameters filled in place. Returns `_IncompatibleKeys(missing=[], unexpected=[])` on success.

## A14 · `model.to(device)` (L81)

- Moves every registered parameter **and buffer** (including `pos_encoding.pe`) to `device`. This works recursively only because everything was registered: `nn.Module` attributes, `nn.ModuleList`, `register_buffer`.
- Tied weights stay tied: `.to()` moves the one shared tensor once.
- **Why:** Phase B creates `input_ids` on the same device (L115). Every op inside forward needs its operands on one device.
- **Not done:** dtype change. Weights stay float32 (`"dtype": "float32"` at L88 is just a label). The placeholder for fp16/bf16/quantization is `scripts/quantization_bonus.py`.

## A15 · `model.eval()` (L82)

- Sets `.training = False` on the model and all submodules (verified: `m.training`, `m.layers[0].dropout.training` go from True to False).
- **Effect in this model:** only the **25 Dropout modules** change behavior (they become identity). The custom LayerNorm has no train/eval difference, and there is no BatchNorm.
- **Why:** dropout randomly zeroes 10% of activations during training. At inference that would make outputs noisy and non-reproducible.
- `generate()` calls `self.eval()` again (language_model.py:244). That is redundant here, but it is a safety net when `generate` is called from elsewhere (e.g. mid-training).
- `eval()` does **not** disable gradient tracking. Phase B wraps generation in `torch.no_grad()` (L121) for that.

## A16 · Runtime dict and handoff (L84–96 → L172–173)

```python
return {"model": model, "tokenizer": tokenizer, "submission_name": "lab3_small_3ep_baseline",
        "dtype": "float32", "artifact_paths": [...4 files...], "device": device}
```
- **Why a dict:** it bundles everything Phase B needs, so `generate_with_runtime(runtime, …)` stays a pure "use" step, separate from the "load" step. That lets the start time at L172 measure **generation only**. `wall_time_sec` (L182) excludes all of Phase A, including the 1 s of imports.
- `submission_name` is hard-coded ("small_3ep_baseline"), which is another sign the folder was assembled from a different run than the committed checkpoint ("checkpoints/tiny").

---

## Consolidated bugs and risks (startup only)

1. **Config/checkpoint mismatch: the script cannot start** (A13). The JSON says 384/6/6/1536/pre, the committed `.pt` holds 256/4/4/1024/post. Fix: commit the matching checkpoint (model weights only, which avoids the 100 MB limit), or regenerate `model_config.json` from `checkpoint["config"]["model_config"]`.
2. **`norm_position` and `num_heads` mismatches are invisible to `strict=True`** (A13). Same shapes, different math. Suggest asserting `checkpoint["config"]["model_config"] == model_config.to_dict()` at L66–79.
3. **`tokenizers>=0.15` in pyproject allows 1.0.0, which breaks `byte_bpe.py:15`** (A2). Only `uv.lock` (0.22.2) saves it. Pin `<1.0`.
4. **Inference imports all of training + generation + tqdm** (A2) because of `src/__init__.py:9–12`.
5. **Optimizer state shipped and loaded** (A10). 42 of the 63.7 MB are unused, and they also count toward `artifact_size_bytes`.
6. **GPU→CPU→GPU weight round trip** (A13/A14) when `device="cuda"`.
7. **Hard 512-token wall** set by `max_seq_len` in the PE buffer (A12.3). Phase B never crops, so a crash happens at T=513 (verified).
8. **`MultiHeadAttention.dropout` built but never used** (attention.py:136).
9. **`_init_weights` is empty** (A12.8). Irrelevant for inference, relevant for training.
10. **Dead config fields:** `num_experts`, `top_k_experts`, `bos_token_id` (model side), `num_kv_heads` (for MHA). `activation` is not validated in `__post_init__`.
11. **Phase B heads-up:** the tokenizer appends `<EOS>` to the prompt (byte_bpe.py:99 with `add_special_tokens=True` from L114).

## Placeholders seen on the startup path (where future features plug in)

| feature | where it would plug in | state |
|---|---|---|
| RoPE | lm.py:64–66 (construct), lm.py:196–201 (forward hook), attention Q/K | class skeleton, never built |
| Learned positions | lm.py:67–68 | class skeleton |
| GQA / MQA | transformer.py:218–221, config.py:93–99 | class skeleton; config accepts it |
| RMSNorm | transformer.py:242–246, lm.py:97–99 | **class works**, not wired |
| GLU / SwiGLU / GeGLU / MoE FFN | feedforward.py:331–340 | return `None` |
| Cross-attention (encoder-decoder) | transformer.py:226–230 | `None` |
| Custom init (N(0,0.02)) | lm.py:116–133 | empty |
| KV cache | would live on each MHA (new attributes built in attention.py:114–136) | absent (Phase B recomputes the whole prefix every token) |
| Quantization / half precision | after A14 (`model.half()` / `scripts/quantization_bonus.py`) | not used |
| RAG / retrieval | before Phase B encode (prompt construction) | absent |
| Training lane | the same constructors are reused by `scripts/train_model.py` → `Trainer`; the checkpoint dict in A10 is the Trainer's output format | "coming later" |

## Math checkpoint → startup stops that build it

| Guide 1 checkpoint | built at (startup) | parameters it creates |
|---|---|---|
| tokens | A8 (`ByteLevelBPETokenizer` + `tokenizer.json`) | vocab 8192, merges 7932, specials 0–3 |
| embedding | A12.2 (+ tie A12.7) | E (8192×384) |
| PE | A12.3 | PE table (1×512×384), buffer |
| QKV | A12.4a (`q/k/v_proj`) ×6 | W_Q, W_K, W_V (384×384) + biases |
| attention | A12.4a (`ScaledDotProductAttention`, `out_proj`) + norm1 + residual dropout | W_O (384×384), γ₁/β₁ |
| FFN | A12.4b (+ norm3) | W₁ (1536×384), W₂ (384×1536), biases, γ₃/β₃ |
| logits | A12.5 + A12.6 (+ tie) | γ_f/β_f, W_out ≡ E |
| sample | A4/A5 (CLI flags, seed) | none |

## Notes for the assembler (C)

- The most useful visual for "already built for you" is the **A13 key table**. Each Phase B stop can link back to the row whose attribute it uses (e.g. the Phase B stop for `self.q_proj(query)` points to `attention.py:125` and A12.4a, which is set by `d_model`).
- Show the A2 cascade as a **detour loop off the highway at L17** ("you asked for one class, Python drove through 22 modules"). Collapse training/generation into a greyed "not needed for inference" branch.
- Show A12 as a **nested constructor tree** that expands per level, with config chips (`d_model=384`, `num_layers=6`, …) attached to the nodes they size. Clicking a config chip in the A9 table should highlight every node it sizes.
- Put the **red "road closed" sign at A13**, quoting the real error, next to the two-config comparison (JSON vs checkpoint). This is the single most important practical lesson of Phase A.
- Probe scripts used for verification: `/tmp/probe/probe.py`, `/tmp/probe/timing.py` (not committed). Reproduce with a venv that has `torch` + `tokenizers==0.22.2` + `tqdm`.
