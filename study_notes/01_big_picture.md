# 01 · The big picture: four programs, one pipeline

[← README / map](README.md) · **01** · [02 Tokenizer →](02_tokenizer.md)

> [!TIP]
> **Hardware analogy for the whole lab.** Think of Lab 3 as building a chip and then running it:
> **①** prepare the input tapes (data + tokenizer) → **②** instantiate the hardware (the model's weight memories) →
> **③** run a *training* loop that adjusts the stored weights → **④** the datapath itself (one forward pass) →
> **⑤** run the finished chip on a new input (generation). The map lanes use exactly these numbers.

---

## 1. Which program do I run, and what does each produce?

```mermaid
flowchart LR
    A["①a download_english_dataset.py"] -->|"tinystories_train_50k.jsonl"| B["①b prepare_packed_dataset.py"]
    T[("english_bytebpe_8k.json<br/>(shipped tokenizer)")] --> B
    B -->|"tokens.bin + index"| C["② train_model.py<br/>--config configs/tiny.yaml"]
    Y[("configs/*.yaml")] --> C
    T --> C
    C -->|"checkpoints/tiny/best_model.pt"| D["⑤ generate_text.py"]
    C -->|"copied into submission/"| E["⑤ submission/standalone_inference.py"]
    T --> D
    T --> E
    style A fill:#f1edfd,stroke:#6a4ce2
    style B fill:#f1edfd,stroke:#6a4ce2
    style C fill:#f1edfd,stroke:#6a4ce2
    style D fill:#f1edfd,stroke:#6a4ce2
    style E fill:#f1edfd,stroke:#6a4ce2
    style T fill:#fdeee5,stroke:#f47230
    style Y fill:#fdeee5,stroke:#f47230
```

| Step | Command (from the repo [README](../README.md)) | Reads | Writes |
|---|---|---|---|
| ①a | `python scripts/download_english_dataset.py --max_examples 50000` | Hugging Face `roneneldan/TinyStories` | `output/english_data/tinystories_train_50k.jsonl` |
| ①b | `python scripts/prepare_packed_dataset.py … --max_seq_len 512 --no_add_special_tokens` | JSONL + tokenizer | `output/packed/tinystories_tiny/` |
| ② | `python scripts/train_model.py --config configs/tiny.yaml` | yaml + tokenizer + packed dir | `checkpoints/tiny/*.pt` |
| ⑤ | `python scripts/generate_text.py --checkpoint … --tokenizer … --prompt "Once upon a time"` | checkpoint + tokenizer | text on screen |

> [!IMPORTANT]
> `output/` and `checkpoints/` are **not in git** (too big). The only trained weights in the repo are
> [`submission/best_model.pt`](../submission/) — see [finding F1](09_extras_tests_findings.md#findings).

---

<a id="p_download"></a>
### Box 1 · `download_english_dataset.py → main()`

| | |
|---|---|
| 📍 **Where** | [`scripts/download_english_dataset.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/download_english_dataset.py#L23-L86 "scripts/download_english_dataset.py::main") |
| 📞 **Called by** | You, once, from the terminal |
| 🎯 **Purpose** | Get raw English text for a tiny model to learn from |
| ⚙️ **Computes** | `datasets.load_dataset("roneneldan/TinyStories")`, keeps the first `--max_examples` rows, writes `{"text": …}` per line |
| ➡️ **Output → goes to** | `tinystories_train_50k.jsonl` → read by [`prepare_packed_dataset.py`](03_data_pipeline.md#p_pack) (and optionally [`train_tokenizer.py`](02_tokenizer.md#p_tok_train)) |

---

<a id="t_main"></a>
## 2. `train_model.py main()`: the conductor

Everything in lanes ②–④ of the map is created by **one function**,
[`main()` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L88-L289 "scripts/train_model.py::main"). Read it as a recipe of 10 steps:

```mermaid
sequenceDiagram
    autonumber
    participant U as You (CLI)
    participant M as train_model.main()
    participant TK as load_tokenizer
    participant MD as TransformerLanguageModel
    participant DS as create_lm_dataset
    participant DL as create_dataloader
    participant TR as create_trainer / Trainer
    U->>M: --config configs/tiny.yaml
    M->>M: load_config() + --experiment merge + CLI overrides
    M->>M: set_seed(42), pick device (cuda / cpu)
    M->>TK: load_tokenizer(config.data.tokenizer_path)
    TK-->>M: tokenizer (vocab 8192, pad=0 bos=1 eos=2)
    M->>MD: ModelConfig(...) then TransformerLanguageModel(cfg).to(device)
    MD-->>M: model (5.26 M params for tiny)
    M->>M: maybe_wrap_data_parallel(model)
    M->>DS: split="train" and split="val"
    DS-->>M: PackedTokenDataset x2
    M->>DL: create_dataloader(train, shuffle=True) / (val, shuffle=False)
    DL-->>M: train_loader, val_loader
    M->>TR: create_trainer(model, loaders, train_config)
    TR-->>M: Trainer (AdamW + WarmupCosineScheduler inside)
    M->>TR: trainer.train(num_epochs)
    TR-->>U: checkpoints/tiny/checkpoint_epoch_N.pt + best_model.pt
```

| # | Line(s) | What happens | Result goes to |
|---:|---|---|---|
| 1 | [`config = load_config(args.config)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L127 "scripts/train_model.py::main@config = load_config(args.config)") | yaml → dict | every later step reads `config[...]` |
| 2 | [experiment merge ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L129-L142 "scripts/train_model.py::main@if args.experiment is not None..config = merged") | `--experiment` overlays one section of a multi-run yaml | `config` |
| 3 | [CLI overrides ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L145-L160 "scripts/train_model.py::main@if args.data_path:..use_bucketed_dataloader") | `--batch_size`, `--learning_rate`, … beat the yaml | `config` |
| 4 | [`set_seed(seed)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L167 "scripts/train_model.py::main@set_seed(seed)") + [device ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L171 "scripts/train_model.py::main@device = torch.device") | repeatability; GPU if available | — |
| 5 | [`load_tokenizer(...)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L180 "scripts/train_model.py::main@tokenizer = load_tokenizer") | [02 Tokenizer](02_tokenizer.md#t_loadtok) | vocab size + special IDs → `ModelConfig`, `create_dataloader` |
| 6 | [`ModelConfig(...)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L185-L202 "scripts/train_model.py::main@model_config = ModelConfig(..eos_token_id=tokenizer.eos_token_id") | yaml `model:` section + tokenizer IDs | `TransformerLanguageModel(model_config)` and the checkpoint |
| 7 | [`TransformerLanguageModel(...)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L206-L208 "scripts/train_model.py::main@model = TransformerLanguageModel..model = maybe_wrap_data_parallel") | builds all weights, moves them to the device | `create_trainer` |
| 8 | [`create_lm_dataset(...)` ×2 ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L216-L217 "scripts/train_model.py::main@train_dataset = create_lm_dataset..val_dataset = create_lm_dataset") | [03 Data](03_data_pipeline.md#t_ds) | dataloaders |
| 9 | [dataloaders ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L224-L249 "scripts/train_model.py::main@train_loader_fn = (..# Create trainer") | batching + padding | `create_trainer` |
| 10 | [`train_config` + `create_trainer` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L251-L272 "scripts/train_model.py::main@train_config = {..device=device,") | flat dict for the Trainer; **`total_steps = len(train_dataloader) × num_epochs`** | [07 Training loop](07_training_loop.md#t_trainer) |
| 11 | [`trainer.train(...)` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L285 "scripts/train_model.py::main@trainer.train(num_epochs") | the actual work | checkpoints |

> [!NOTE]
> `train_config["model_config"] = model_config.to_dict()` (step 10) is **why a checkpoint knows its own
> architecture**: `Trainer.save_checkpoint` stores `self.config`, and `generate_text.py` later reads
> `checkpoint["config"]["model_config"]` to rebuild the exact same model ([08 Generation](08_generation.md#g_load)).

---

<a id="f_yaml"></a>
### Box 6 · `configs/tiny.yaml`: every knob in one file

| | |
|---|---|
| 📍 **Where** | [`configs/tiny.yaml` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/configs/tiny.yaml "configs/tiny.yaml") · siblings: [`small.yaml` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/configs/small.yaml "configs/small.yaml"), [`tiny_post.yaml` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/configs/tiny_post.yaml "configs/tiny_post.yaml"), `report_*_3ep.yaml` |
| 📞 **Read by** | [`load_config()`](#t_config) |
| ➡️ **Goes to** | `model:` → `ModelConfig` · `data:` → tokenizer path + dataset · `training:` → loaders, AdamW, scheduler, Trainer |

| Section | Key | tiny | small | Who consumes it |
|---|---|---:|---:|---|
| `model` | `d_model` / `num_layers` / `num_heads` / `d_ff` | 256 / 4 / 4 / 1024 | 384 / 6 / 6 / 1536 | [`ModelConfig`](04_model_forward.md#t_mcfg) |
| `model` | `max_seq_len` | 512 | 512 | positional-encoding table size; JSONL length filter |
| `model` | `norm_position` | `pre` (`tiny_post.yaml`: `post`) | `pre` | [`TransformerDecoderLayer`](05_components.md#l_layer) |
| `model` | `activation` | `gelu` | `gelu` | [`get_activation`](05_components.md#f_gelu) |
| `data` | `data_path` | `output/packed/tinystories_tiny` | `…_small` | [`create_lm_dataset`](03_data_pipeline.md#t_ds) |
| `training` | `batch_size` | 16 | 12 | `create_dataloader` |
| `training` | `learning_rate` / `weight_decay` | 3e-4 / 0.01 | 3e-4 / 0.01 | AdamW |
| `training` | `warmup_steps` | 200 | 500 | [`WarmupCosineScheduler`](07_training_loop.md#t_sched) |
| `training` | `max_grad_norm` / `gradient_accumulation_steps` | 1.0 / 1 | 1.0 / 1 | [`Trainer.train_epoch`](07_training_loop.md#s_step) |
| `training` | `checkpoint_dir` | `checkpoints/tiny` | `checkpoints/small` | [`save_checkpoint`](07_training_loop.md#s_save) |

---

<a id="t_config"></a>
### Box 8 · `load_config()`

| | |
|---|---|
| 📍 **Where** | [`scripts/train_model.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L32-L36 "scripts/train_model.py::load_config") |
| 📞 **Called by** | `main()` step 1 |
| ⚙️ **Computes** | `yaml.safe_load(f)` — that's all. The merging/overrides live in `main()` |
| ➡️ **Returns → goes to** | `dict` with keys `model`, `data`, `training` → used for the rest of `main()` |

```python
def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config
```

<a id="t_seed"></a>
### Box 9 · `set_seed(seed)`

| | |
|---|---|
| 📍 **Where** | [`scripts/train_model.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L39-L45 "scripts/train_model.py::set_seed") |
| 📞 **Called by** | `main()` step 4 |
| ⚙️ **Computes** | seeds `random`, `numpy`, `torch` (CPU + all GPUs) → same initial weights, same shuffle order, same dropout masks |
| ➡️ **Returns** | `None` |

<a id="t_dp"></a>
### Box 13 · `maybe_wrap_data_parallel(model, device)`

| | |
|---|---|
| 📍 **Where** | [`scripts/train_model.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L48-L63 "scripts/train_model.py::maybe_wrap_data_parallel") |
| 📞 **Called by** | `main()` step 7 |
| 🎯 **Purpose** | Use every GPU on the box: `nn.DataParallel` splits each batch across GPUs and sums gradients back on GPU 0 |
| ➡️ **Returns → goes to** | `model` (wrapped if `torch.cuda.device_count() > 1`) → `create_trainer` |
| ⚠️ **Side effect** | Parameter names gain a `module.` prefix in the checkpoint → that is why [`maybe_strip_module_prefix`](08_generation.md#g_load) exists |

---

## 3. How the training-run objects reference each other at runtime

This is the "who holds a pointer to whom" view (like a block diagram of which unit owns which register file):

```mermaid
flowchart TB
    TR["Trainer"] -->|".model"| M["TransformerLanguageModel"]
    TR -->|".optimizer"| O["torch.optim.AdamW"]
    TR -->|".scheduler"| S["WarmupCosineScheduler"]
    TR -->|".loss_fn"| L["LanguageModelingLoss"]
    TR -->|".train_dataloader / .val_dataloader"| DL["DataLoader(collate_fn)"]
    TR -->|".scaler"| G["GradScaler (AMP, off by default)"]
    S -->|"writes lr into"| O
    O -->|"holds references to every"| P["nn.Parameter of the model"]
    M --> P
    DL -->|".dataset"| PD["PackedTokenDataset"]
    PD -->|"np.memmap"| F[("tokens.bin")]
```

**Next:** how text becomes the integers that flow through all of this → [02 Tokenizer](02_tokenizer.md)
