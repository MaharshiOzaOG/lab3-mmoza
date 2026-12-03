# Lab 3 study notes: how the decoder-only LLM is wired, box by box

This folder explains **every important function in Lab 3**: where it lives, who calls it and why, what it computes,
what it returns, and **where that result goes next**. Every code reference is a link to the **exact lines** on GitHub.
Every figure was produced by running **your** code and **your** trained checkpoint (`submission/best_model.pt`).

> Written for a hardware person: each page starts with a hardware analogy, and [06 · Hardware view](06_hardware_view.md)
> re-reads the whole model as GEMMs, reductions, bytes and FLOPs.

---

## The map

[![Lab 3 pipeline map — click to open the interactive version](figures/00_pipeline_map.png)](https://raw.githack.com/MaharshiOzaOG/lab3-mmoza/main/study_notes/pipeline_map.html)

**Interactive version:** [`pipeline_map.html`](pipeline_map.html). **Hover** a box to see its card (what it does, who calls it,
what it returns). **Click** a box to jump to the exact code lines. **Click a purple pill** to jump to a box in another lane.
There is also a search box. Ways to open it:
[**open in browser (raw.githack)**](https://raw.githack.com/MaharshiOzaOG/lab3-mmoza/main/study_notes/pipeline_map.html) ·
[htmlpreview](https://htmlpreview.github.io/?https://github.com/MaharshiOzaOG/lab3-mmoza/blob/main/study_notes/pipeline_map.html) ·
or clone the repo and double-click the file.

| Colour | Meaning | | Line | Meaning |
|---|---|---|---|---|
| 🟪 purple | entry-point script you run | | solid grey → | data flows |
| 🟦 blue | function / method | | dashed purple → | "calls" |
| 🟩 green | `nn.Module` (owns weights or buffers) | | purple pill `→ #N` | continues at box N (another lane) |
| 🟨 yellow | tensor / batch in flight | | numbered badge | box number used everywhere in these notes |
| 🟧 orange | file on disk | | green frame | one `TransformerDecoderLayer` (repeated `num_layers` times) |

---

## Calling pipelines: every call, in order, with its exact calling line

| Page | Starts at | Ends at | Rows |
|---|---|---|---:|
| [**calling_pipeline_train.html**](https://raw.githack.com/MaharshiOzaOG/lab3-mmoza/main/study_notes/calling_pipeline_train.html) ([file](calling_pipeline_train.html)) | `$ python scripts/train_model.py --config …` | `best_model.pt` on disk | 227 |
| [**calling_pipeline_inference.html**](https://raw.githack.com/MaharshiOzaOG/lab3-mmoza/main/study_notes/calling_pipeline_inference.html) ([file](calling_pipeline_inference.html)) | `$ python scripts/generate_text.py …` and `$ python submission/standalone_inference.py …` | text in the terminal / `output.json` | 339 |

Each row is one call that really happens. **Click the name** → the callee's definition. **Click the 📞 chip** (or the code
under it) → the exact line in the caller that makes the call. **Hover** → summary, caller, return value, full call stack.
Both pages start with *"How does `self.model(x)` end up inside `forward()`?"*: the `nn.Module.__call__` → `_call_impl` →
`self.forward` hop, linked to the exact lines inside PyTorch. Rebuild with `python study_notes/tools/build_calling.py`
(it fails if any call line moved; the data is in `tools/calling_data.py`).

---

## One token's journey in 11 steps

Follow the word **"little"** from a story file to a prediction (box numbers from the map):

| Step | Box | What happens to "little" | Shape |
|---:|---:|---|---|
| 1 | [4](03_data_pipeline.md#p_pack) | `prepare_packed_dataset.py` encodes the story; `␣little` → **ID 399**, written as 2 bytes into `tokens.bin` | `uint16` |
| 2 | [15](03_data_pipeline.md#t_packed) | `PackedTokenDataset[i]` reads the story; `input_ids` has 399 at position *t*, `target_ids` has the **next** token (`␣girl`, ID 445) at *t* | `(L-1,)` |
| 3 | [18](03_data_pipeline.md#t_collate) | `collate_fn` pads 16 stories to the same length, builds `attention_mask` | `(16, T)` |
| 4 | [33](05_components.md#m_emb) | `token_embedding` reads **row 399** of the 8192×256 table | `(16, T, 256)` |
| 5 | [34](05_components.md#m_pos) | `+ pe[t]` — a sin/cos pattern unique to position *t* | same |
| 6 | [35](05_components.md#m_mask) | the mask lets position *t* see only positions ≤ *t* (and no PAD) | `(16,1,T,T)` |
| 7 | [38–43](05_components.md#a_mha) | attention: "little" builds a query, compares it with the keys of `Once … a`, mixes in their values | `(16, T, 256)` |
| 8 | [46–48](05_components.md#f_ffn) | feed-forward: 256 → 1024 → GELU → 256, on "little" alone | same |
| 9 | [36](05_components.md#l_layer) | steps 7–8 repeat in 4 layers (residual adds + LayerNorms) | same |
| 10 | [51](04_model_forward.md#m_head) | `lm_head`: dot product with **all 8192** embedding rows → a score per word | `(16, T, 8192)` |
| 11 | [25](07_training_loop.md#s_loss) | training: cross-entropy wants a high score for `␣girl` → `backward()` → AdamW nudges every weight that took part | scalar |
| 11′ | [60–63](08_generation.md#g_last) | generation: softmax of the **last** position → `␣girl` 0.72, `␣boy` 0.20 … → sample one → append → repeat | `(1, 8192)` |

---

## Pages

| # | Page | You will learn | Figures |
|---:|---|---|---|
| 01 | [Big picture](01_big_picture.md) | the 4 programs, `train_model.main()` step by step, the yaml, who owns whom | sequence + ownership diagrams |
| 02 | [Tokenizer](02_tokenizer.md) | byte-level BPE, special tokens, `encode`/`decode`, **the EOS finding** | real tokenization |
| 03 | [Data pipeline](03_data_pipeline.md) | packed files, memmap, the shift-by-one, padding + masks | packed layout, real batch |
| 04 | [Model forward](04_model_forward.md) | `ModelConfig`, what `__init__` builds, `forward` with real shapes, weight tying, init | parameter breakdown, residual stream |
| 05 | [Components](05_components.md) | embedding, positional encoding, masks, LayerNorm, attention (Q/K/V, heads, softmax), FFN, GELU, pre vs post norm, what is still TODO | embeddings, PE, masks, real attention heads, LayerNorm/GELU |
| 06 | [Hardware view](06_hardware_view.md) | GEMM shapes, FLOPs, arithmetic intensity, memory, tensor cores, KV cache | generation cost |
| 07 | [Training loop](07_training_loop.md) | loss, backward, accumulation, clipping, AdamW, LR schedule, metrics, checkpoints | LR schedule, accumulation timeline |
| 08 | [Generation](08_generation.md) | the autoregressive loop, temperature / top-k / top-p / beam, real outputs, standalone script | next-token distribution, temperature |
| 09 | [Extras, tests, findings](09_extras_tests_findings.md) | quantization bonus (measured), validator, SFT stubs, the test suite, **13 findings** | — |
| 10 | [Function index](10_function_index.md) | **all 272** functions/classes: link, docstring, where referenced, TODO status | — |

### Function card format (used on every page)

| | |
|---|---|
| 📍 **Where** | file + exact lines (click ↗) |
| 📞 **Called by** | which function(s) call it |
| 🎯 **Purpose** | why it exists |
| ⚙️ **Computes** | what it actually does to the data |
| ➡️ **Returns → goes to** | its output, and the next box that consumes it |

---

## Key numbers (all measured or counted from the repo)

| | tiny (checkpoint in repo) | small (`configs/small.yaml`) |
|---|---:|---:|
| `d_model` · layers · heads · `head_dim` · `d_ff` | 256 · 4 · 4 · 64 · 1024 | 384 · 6 · 6 · 64 · 1536 |
| parameters (embedding shared with `lm_head`) | **5 256 704** | **13 793 280** |
| vocabulary · max sequence length | 8 192 · 512 | 8 192 · 512 |
| forward FLOPs per token | 11.3 M | 29.4 M |
| share of forward FLOPs in `lm_head` | **37 %** | 21 % |
| training stories / optimizer steps per epoch | ≈ 48 270 / 3 017 (batch 16) | ≈ 48 270 / ≈ 4 023 (batch 12) |
| your report, 3 epochs: val loss · perplexity | 3.63 · 38.2 (post-norm: 3.52 · 34.2) | 3.09 · 22.3 |
| tests | 34 pass · 3 fail (all GQA, not implemented) | |

---

<a id="table"></a>
## Every box on the map, with links

<!-- MAP-TABLE:START -->

#### ① PREPARE — run once, before training

| # | Box on the map | What it does | Code | Explained in |
|---:|---|---|---|---|
| **1** | `download_english_dataset.py` | Downloads TinyStories from Hugging Face and writes one JSON object per line: {"text": ...}. | [`download_english_dataset.py:23-86` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/download_english_dataset.py#L23-L86 "scripts/download_english_dataset.py::main") | [01 →](01_big_picture.md#p_download) |
| **2** | `train_tokenizer.py` | Learns a BPE / byte-BPE / char vocabulary from the JSONL text. Optional: the repo already ships a trained 8K byte-BPE. | [`train_tokenizer.py:63-187` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_tokenizer.py#L63-L187 "scripts/train_tokenizer.py::main") | [02 →](02_tokenizer.md#p_tok_train) |
| **3** | `english_bytebpe_8k.json` | The trained byte-level BPE: vocabulary + merge rules. ID 0=<PAD>, 1=<BOS>, 2=<EOS>, 3=<UNK>. | [`english_bytebpe_8k.json` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/assets/tokenizers/english_bytebpe_8k.json "assets/tokenizers/english_bytebpe_8k.json") | [02 →](02_tokenizer.md#f_tok) |
| **4** | `prepare_packed_dataset.py` | Tokenizes every story ONCE, drops ones longer than max_seq_len, writes all IDs back-to-back as uint16. | [`prepare_packed_dataset.py:59-171` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L59-L171 "scripts/prepare_packed_dataset.py::main") | [03 →](03_data_pipeline.md#p_pack) |
| **5** | `tokens.bin + offsets/lengths/*_idx.npy` | Flat token array + where each story starts/ends + which stories are train/val/test + metadata.json. | [`prepare_packed_dataset.py:142-168` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L142-L168 "scripts/prepare_packed_dataset.py::main@np.save(output_dir / ..json.dump(metadata") | [03 →](03_data_pipeline.md#f_packed) |
| **6** | `configs/tiny.yaml` | All hyper-parameters: d_model, layers, heads, batch size, lr, warmup, data path, checkpoint dir. | [`tiny.yaml` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/configs/tiny.yaml "configs/tiny.yaml") | [01 →](01_big_picture.md#f_yaml) |

#### ② TRAINING RUN — scripts/train_model.py main() builds everything

| # | Box on the map | What it does | Code | Explained in |
|---:|---|---|---|---|
| **7** | `train_model.py` | The conductor: builds tokenizer, model, data, optimizer, scheduler, trainer, then calls trainer.train(). | [`train_model.py:88-289` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L88-L289 "scripts/train_model.py::main") | [01 →](01_big_picture.md#t_main) |
| **8** | `load_config()` | yaml.safe_load the config; optionally merge an --experiment section; apply --batch_size etc. | [`train_model.py:32-36` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L32-L36 "scripts/train_model.py::load_config") | [01 →](01_big_picture.md#t_config) |
| **9** | `set_seed(seed)` | Seeds every random number generator so runs are repeatable. | [`train_model.py:39-45` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L39-L45 "scripts/train_model.py::set_seed") | [01 →](01_big_picture.md#t_seed) |
| **10** | `load_tokenizer(path)` | Peeks at the JSON to pick the right class (char / bpe / byte_bpe), then .load() it. | [`loading.py:29-41` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/loading.py#L29-L41 "src/tokenizer/loading.py::load_tokenizer") | [02 →](02_tokenizer.md#t_loadtok) |
| **11** | `ModelConfig(...)` | Holds every architecture choice; __post_init__ validates (d_model % num_heads == 0, valid names…). | [`config.py:12-171` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/config.py#L12-L171 "src/model/config.py::ModelConfig") | [04 →](04_model_forward.md#t_mcfg) |
| **12** | `TransformerLanguageModel` | Creates embedding, positional encoding, N decoder layers, final LayerNorm, lm_head and ties lm_head.weight = embedding.weight. | [`language_model.py:51-114` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L51-L114 "src/model/language_model.py::TransformerLanguageModel.__init__") | [04 →](04_model_forward.md#t_model) |
| **13** | `maybe_wrap_data_parallel()` | Wraps the model in nn.DataParallel when several GPUs are visible (adds the 'module.' prefix to weight names). | [`train_model.py:48-63` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L48-L63 "scripts/train_model.py::maybe_wrap_data_parallel") | [01 →](01_big_picture.md#t_dp) |
| **14** | `create_lm_dataset()` | Chooses the dataset class by looking for metadata.json in data_path. | [`train_model.py:66-86` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L66-L86 "scripts/train_model.py::create_lm_dataset") | [03 →](03_data_pipeline.md#t_ds) |
| **15** | `PackedTokenDataset` | memmaps tokens.bin; item i = tokens[offset:offset+len]; returns ids[:-1] and ids[1:] (shift by one). | [`packed_dataset.py:29-86` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/packed_dataset.py#L29-L86 "src/data/packed_dataset.py::PackedTokenDataset") | [03 →](03_data_pipeline.md#t_packed) |
| **16** | `LanguageModelingDataset` | Reads + tokenizes the whole JSONL in RAM, shuffles with split_seed, slices train/val/test. | [`dataset.py:16-150` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L16-L150 "src/data/dataset.py::LanguageModelingDataset") | [03 →](03_data_pipeline.md#t_jsonl) |
| **17** | `create_dataloader()` | Wraps the dataset in a torch DataLoader that shuffles, batches, and pads via collate_fn. | [`dataloader.py:69-106` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L69-L106 "src/data/dataloader.py::create_dataloader") | [03 →](03_data_pipeline.md#t_loader) |
| **18** | `collate_fn(batch)` | Pads the list of variable-length examples to the longest one with PAD=0 and builds attention_mask. | [`dataloader.py:25-66` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L25-L66 "src/data/dataloader.py::collate_fn") | [03 →](03_data_pipeline.md#t_collate) |
| **19** | `create_trainer()` | Builds torch.optim.AdamW(lr, weight_decay) and the LR scheduler, then the Trainer object. | [`trainer.py:323-368` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L323-L368 "src/training/trainer.py::create_trainer") | [07 →](07_training_loop.md#t_trainer) |
| **20** | `WarmupCosineScheduler` | Linear warm-up for warmup_steps, then cosine decay to min_lr. Writes the lr into optimizer.param_groups. | [`scheduler.py:123-176` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/scheduler.py#L123-L176 "src/training/scheduler.py::WarmupCosineScheduler") | [07 →](07_training_loop.md#t_sched) |
| **21** | `Trainer.train(num_epochs)` | For each epoch: train_epoch() → validate() → save_checkpoint(); keeps best_model.pt by val loss. | [`trainer.py:279-318` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L279-L318 "src/training/trainer.py::Trainer.train") | [07 →](07_training_loop.md#t_train) |

#### ③ ONE TRAINING STEP — Trainer.train_epoch(), repeated for every batch

| # | Box on the map | What it does | Code | Explained in |
|---:|---|---|---|---|
| **22** | `Trainer.train_epoch()` | model.train(); for every batch: forward, loss, backward, (maybe) optimizer step, metrics. | [`trainer.py:102-180` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L102-L180 "src/training/trainer.py::Trainer.train_epoch") | [07 →](07_training_loop.md#s_epoch) |
| **23** | `(input_ids, target_ids, mask)` | One padded batch from the DataLoader, copied to GPU/CPU. | [`trainer.py:116-119` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L116-L119 "src/training/trainer.py::Trainer.train_epoch@for batch_idx..attention_mask = attention_mask.to") | [07 →](07_training_loop.md#s_batch) |
| **24** | `self.model(input_ids, attention_mask)` | Runs TransformerLanguageModel.forward (optionally under autocast for AMP). | [`trainer.py:123` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L123 "src/training/trainer.py::Trainer.train_epoch@logits, _ = self.model(input_ids") | [07 →](07_training_loop.md#s_fwd) |
| **25** | `LanguageModelingLoss` | Flattens logits to (B·T, V) and targets to (B·T,), averages −log p(correct token) over non-PAD positions. | [`loss.py:34-67` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L34-L67 "src/training/loss.py::LanguageModelingLoss.forward") | [07 →](07_training_loop.md#s_loss) |
| **26** | `loss / accum_steps → backward()` | Autograd walks the graph backwards and ADDS ∂loss/∂w into every parameter's .grad. | [`trainer.py:132-138` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L132-L138 "src/training/trainer.py::Trainer.train_epoch@raw_loss = loss.detach()..loss.backward()") | [07 →](07_training_loop.md#s_back) |
| **27** | `clip → optimizer.step → zero_grad → scheduler.step` | Caps global grad norm at 1.0, AdamW updates weights, clears .grad, moves lr one step, global_step += 1. | [`trainer.py:140-161` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L140-L161 "src/training/trainer.py::Trainer.train_epoch@should_step = ..self.global_step += 1") | [07 →](07_training_loop.md#s_step) |
| **28** | `compute_all_metrics → MetricsTracker` | perplexity = exp(loss); accuracy = argmax==target on non-PAD; top-5; tracker keeps running means. | [`loss.py:248-273` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/loss.py#L248-L273 "src/training/loss.py::compute_all_metrics") | [07 →](07_training_loop.md#s_metrics) |
| **29** | `Trainer.validate()` | Same forward + loss + metrics on the val split, without gradients or dropout. | [`trainer.py:182-212` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L182-L212 "src/training/trainer.py::Trainer.validate") | [07 →](07_training_loop.md#s_val) |
| **30** | `Trainer.save_checkpoint()` | Saves epoch, global_step, model/optimizer/scheduler state, best_val_loss, config (incl. model_config). | [`trainer.py:214-248` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L214-L248 "src/training/trainer.py::Trainer.save_checkpoint") | [07 →](07_training_loop.md#s_save) |
| **31** | `checkpoint_epoch_N.pt · best_model.pt` | A Python dict pickled by torch.save. model_state_dict = 69 tensors for the tiny model. | [`trainer.py:224-236` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/training/trainer.py#L224-L236 "src/training/trainer.py::Trainer.save_checkpoint@checkpoint = {..}") | [07 →](07_training_loop.md#f_ckpt) |

#### ④ INSIDE model(input_ids) — TransformerLanguageModel.forward()

| # | Box on the map | What it does | Code | Explained in |
|---:|---|---|---|---|
| **32** | `TransformerLanguageModel.forward` | ids → embedding → +position → masks → N decoder layers → final norm → lm_head. | [`language_model.py:135-216` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L135-L216 "src/model/language_model.py::TransformerLanguageModel.forward") | [04 →](04_model_forward.md#m_fwd) |
| **33** | `token_embedding` | Row lookup: each ID picks its row of a 8192×d table (a gather, no multiply). | [`language_model.py:159` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L159 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.token_embedding") | [05 →](05_components.md#m_emb) |
| **34** | `SinusoidalPositionalEncoding` | Adds a fixed sin/cos pattern (precomputed buffer, not learned) so the model knows token order. | [`positional.py:22-93` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L22-L93 "src/components/positional.py::SinusoidalPositionalEncoding") | [05 →](05_components.md#m_pos) |
| **35** | `create_causal_mask × create_padding_mask` | 1 where query i may look at key j (j ≤ i AND key is not PAD), else 0. | [`language_model.py:171-183` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L171-L183 "src/model/language_model.py::TransformerLanguageModel.forward@causal_mask = create..mask = causal_mask *") | [05 →](05_components.md#m_mask) |
| **36** | `TransformerDecoderLayer.forward` | One block: attention sub-layer + feed-forward sub-layer, each wrapped in a residual + LayerNorm. | [`transformer.py:252-320` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L252-L320 "src/components/transformer.py::TransformerDecoderLayer.forward") | [05 →](05_components.md#l_layer) |
| **37** | `norm1 (LayerNorm)` | Per token: subtract mean, divide by std over the d features, then × weight + bias. | [`normalization.py:69-98` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L69-L98 "src/components/normalization.py::LayerNorm.forward") | [05 →](05_components.md#l_norm1) |
| **38** | `MultiHeadAttention.forward` | Self-attention: every token mixes in information from earlier tokens, H heads in parallel. | [`attention.py:181-227` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L181-L227 "src/components/attention.py::MultiHeadAttention.forward") | [05 →](05_components.md#a_mha) |
| **39** | `q_proj · k_proj · v_proj` | Three GEMMs: (B·T, d) @ (d, d). Same input, three different learned weight matrices. | [`attention.py:205-207` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L205-L207 "src/components/attention.py::MultiHeadAttention.forward@Q = self.q_proj..V = self.v_proj") | [05 →](05_components.md#a_proj) |
| **40** | `_split_heads` | Reinterprets d as H × head_dim and moves heads in front: no data math, only a new view. | [`attention.py:138-158` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L138-L158 "src/components/attention.py::MultiHeadAttention._split_heads") | [05 →](05_components.md#a_split) |
| **41** | `ScaledDotProductAttention` | Scores = QKᵀ/√dₖ; masked_fill(mask==0, −inf); softmax over keys; dropout; weights @ V. | [`attention.py:42-91` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L42-L91 "src/components/attention.py::ScaledDotProductAttention.forward") | [05 →](05_components.md#a_sdpa) |
| **42** | `_combine_heads` | Undo the split: (B,H,T,hd) → (B,T,H·hd=d). contiguous() makes a real memory copy. | [`attention.py:160-179` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L160-L179 "src/components/attention.py::MultiHeadAttention._combine_heads") | [05 →](05_components.md#a_comb) |
| **43** | `out_proj` | Mixes the concatenated heads back into one d-dim vector per token. | [`attention.py:225` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L225 "src/components/attention.py::MultiHeadAttention.forward@output = self.out_proj") | [05 →](05_components.md#a_out) |
| **44** | `x = x + dropout(attn)` | Adds the attention result ONTO the running vector (the residual stream) instead of replacing it. | [`transformer.py:283` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L283 "src/components/transformer.py::TransformerDecoderLayer.forward@x = x + self.dropout(attn_output)") | [05 →](05_components.md#l_res) |
| **45** | `norm3 (LayerNorm)` | Same LayerNorm math, separate weights. (norm2 is reserved for cross-attention, unused here.) | [`transformer.py:296` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L296 "src/components/transformer.py::TransformerDecoderLayer.forward@normed = self.norm3(x)") | [05 →](05_components.md#l_norm1) |
| **46** | `linear1` | Expand each token to d_ff = 4·d features (1024 for tiny). | [`feedforward.py:79` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L79 "src/components/feedforward.py::PositionWiseFeedForward.forward@x = self.linear1(x)") | [05 →](05_components.md#f_ffn) |
| **47** | `GELU` | Smooth non-linearity ≈ x·Φ(x). Picked by get_activation('gelu'). | [`activation.py:78-93` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/activation.py#L78-L93 "src/components/activation.py::GELU.forward") | [05 →](05_components.md#f_gelu) |
| **48** | `dropout → linear2` | Project back down to d so the result can be added to the residual stream. | [`feedforward.py:81-82` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L81-L82 "src/components/feedforward.py::PositionWiseFeedForward.forward@x = self.dropout(x)..x = self.linear2(x)") | [05 →](05_components.md#f_ffn) |
| **49** | `x = x + dropout(ffn)` | Second residual add. Output goes to the next layer (or to final_norm after the last one). | [`transformer.py:298` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L298 "src/components/transformer.py::TransformerDecoderLayer.forward@x = x + self.dropout(ffn_output)") | [05 →](05_components.md#l_res) |
| **50** | `final_norm (LayerNorm)` | One more LayerNorm so the vectors fed to lm_head have a stable scale. | [`language_model.py:208` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L208 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.final_norm(x)") | [04 →](04_model_forward.md#m_final) |
| **51** | `lm_head  (tied)` | Dot product of each token vector with ALL 8192 embedding rows = a score per vocabulary word. | [`language_model.py:212` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L212 "src/model/language_model.py::TransformerLanguageModel.forward@logits = self.lm_head(x)") | [04 →](04_model_forward.md#m_head) |
| **52** | `logits (B, T, 8192)` | logits[b, t, v] = how much the model believes token v comes right after position t. | [`language_model.py:216` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L216 "src/model/language_model.py::TransformerLanguageModel.forward@return logits, hidden_states") | [04 →](04_model_forward.md#m_logits) |

#### ⑤ INFERENCE — turning logits into text

| # | Box on the map | What it does | Code | Explained in |
|---:|---|---|---|---|
| **53** | `generate_text.py` | CLI: load tokenizer + checkpoint, build model, then TextGenerator / BeamSearch / compare. | [`generate_text.py:44-212` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/generate_text.py#L44-L212 "scripts/generate_text.py::main") | [08 →](08_generation.md#g_script) |
| **54** | `torch.load → from_dict → load_state_dict` | Rebuild the SAME architecture from checkpoint['config']['model_config'], copy weights in by name. | [`generate_text.py:138-155` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/generate_text.py#L138-L155 "scripts/generate_text.py::main@checkpoint = torch.load..model.eval()") | [08 →](08_generation.md#g_load) |
| **55** | `TextGenerator.generate(prompt)` | encode prompt → tensor (1,T) → repeat for num_return_sequences → _generate_tokens → decode each row. | [`generator.py:39-97` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L39-L97 "src/generation/generator.py::TextGenerator.generate") | [08 →](08_generation.md#g_gen) |
| **56** | `tokenizer.encode(prompt)` | Text → IDs. With add_special_tokens=True it wraps in [1] … [2]: the prompt ENDS with <EOS>. | [`byte_bpe.py:93-100` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L93-L100 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.encode") | [02 →](02_tokenizer.md#g_enc) |
| **57** | `_generate_tokens` | Autoregressive loop. Each iteration re-runs the WHOLE sequence through the model (no KV cache). | [`generator.py:99-166` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L99-L166 "src/generation/generator.py::TextGenerator._generate_tokens") | [08 →](08_generation.md#g_loop) |
| **58** | `standalone_inference.py` | Self-contained copy of the pipeline for grading. Uses model.generate() and prints a JSON report. | [`standalone_inference.py:99-149` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/submission/standalone_inference.py#L99-L149 "submission/standalone_inference.py::generate_with_runtime") | [08 →](08_generation.md#g_stand) |
| **59** | `model.generate()` | Same loop as _generate_tokens but inside the model; top_p is accepted but ignored (pass). | [`language_model.py:218-296` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L218-L296 "src/model/language_model.py::TransformerLanguageModel.generate") | [08 →](08_generation.md#g_mgen) |
| **60** | `logits[:, -1, :] / temperature` | Take the prediction made at the final position; divide by T to sharpen (T<1) or flatten (T>1). | [`generator.py:129-134` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L129-L134 "src/generation/generator.py::TextGenerator._generate_tokens@logits = logits[:, -1, :]..logits = logits / temperature") | [08 →](08_generation.md#g_last) |
| **61** | `_top_k_filtering` | torch.topk then scatter the k values into a tensor full of −inf. | [`generator.py:168-191` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L168-L191 "src/generation/generator.py::TextGenerator._top_k_filtering") | [08 →](08_generation.md#g_topk) |
| **62** | `_top_p_filtering` | Sort, softmax, cumsum; drop tokens after the mass passes p (always keep the best one). | [`generator.py:193-233` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L193-L233 "src/generation/generator.py::TextGenerator._top_p_filtering") | [08 →](08_generation.md#g_topp) |
| **63** | `softmax → multinomial  /  argmax` | Pick the next ID (random by probability, or greedy), append it, stop if every row produced <EOS>. | [`generator.py:147-163` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L147-L163 "src/generation/generator.py::TextGenerator._generate_tokens@if do_sample..if (next_token == self.tokenizer.eos_token_id).all()") | [08 →](08_generation.md#g_sample) |
| **64** | `tokenizer.decode(ids)` | IDs → bytes → UTF-8 text, dropping <PAD>/<BOS>/<EOS>/<UNK>. | [`byte_bpe.py:102-111` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L102-L111 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.decode") | [02 →](02_tokenizer.md#g_dec) |
| **65** | `BeamSearchGenerator.generate` | Keeps beam_width partial sentences, extends each by its top tokens, keeps the best by log-prob / length^α. | [`generator.py:294-348` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/generation/generator.py#L294-L348 "src/generation/generator.py::BeamSearchGenerator.generate") | [08 →](08_generation.md#g_beam) |

<!-- MAP-TABLE:END -->

---

<a id="extending"></a>
## Extending: connecting new code to the pipeline

When you add something (RoPE, RMSNorm, GQA, a KV cache, SwiGLU, MoE, SFT…), say *"connect X to the pipeline"*. That means:

1. **Map box** — add a node in [`tools/pipeline_data.py`](tools/pipeline_data.py) (`spec` = the symbol, `doc` = page#anchor,
   `what / called_by / returns`), put its id in a lane row, add edges for who calls it and where its output goes.
2. **Card** — add a function card with `<a id="node_id"></a>` on the right page.
3. **Rebuild** (from the repo root):

```bash
python study_notes/tools/build_map.py
```

```bash
python study_notes/tools/function_index.py
```

```bash
python study_notes/tools/links.py
```

```bash
python study_notes/tools/make_figures.py
```

`links.py` re-points **every** code link to the latest commit that touched code and fails loudly if a function was
renamed or moved. Each link carries a *spec* as its link title (visible as a tooltip on GitHub), e.g.
`src/components/attention.py::MultiHeadAttention.forward@Q = self.q_proj`; the script resolves the spec,
not the URL, so line numbers never go stale.

### Folder layout

```text
study_notes/
├── README.md                 ← you are here (map + tour + box table)
├── 01_big_picture.md … 10_function_index.md
├── pipeline_map.html         ← interactive map (hover / click)
├── calling_pipeline_train.html / calling_pipeline_inference.html  ← every call, with calling lines
├── figures/                  ← every image (regenerate with tools/make_figures.py)
└── tools/
    ├── pipeline_data.py      ← the boxes + edges of the map (single source of truth)
    ├── build_map.py          ← draws pipeline_map.html + figures/00_pipeline_map.png + the box table above
    ├── links.py              ← resolves "path::symbol" → GitHub URL with exact line numbers
    ├── function_index.py     ← writes 10_function_index.md
    ├── calling_data.py / build_calling.py  ← the two calling pipelines
    └── make_figures.py       ← runs the real model/tokenizer to make the figures
```
