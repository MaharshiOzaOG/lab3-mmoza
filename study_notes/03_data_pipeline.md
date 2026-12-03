# 03 · Data pipeline: from stories on disk to a `(B, T)` batch

[← 02 Tokenizer](02_tokenizer.md) · **03** · [04 Model forward →](04_model_forward.md) · [map](README.md#the-map)

> [!TIP]
> **Hardware analogy.** `prepare_packed_dataset.py` is a **DMA pre-load**: do the expensive tokenization once and
> lay the result out as one contiguous array plus a descriptor table (`offsets`, `lengths`). At training time
> `np.memmap` lets the OS page in only the bytes that are touched, like demand paging from a ROM image.
> `collate_fn` is the **packer** that turns ragged records into one rectangular tile (`B × T`) that a GEMM can consume,
> with a **valid mask** (`attention_mask`) for the padded lanes.

```mermaid
flowchart LR
    J[("stories .jsonl")] -->|"encode() once"| P["prepare_packed_dataset.main"]
    P --> F[("tokens.bin<br/>offsets.npy · lengths.npy<br/>train/val/test_idx.npy<br/>metadata.json")]
    F -->|"np.memmap"| D["PackedTokenDataset<br/>__getitem__(i)"]
    D -->|"(x[L-1], y[L-1])  ×B"| C["collate_fn<br/>pad_sequence + mask"]
    C -->|"(B,T) ×3"| TR["Trainer.train_epoch"]
    S["DataLoader<br/>(shuffle, batch_size)"] -. "asks for B indices" .-> D
    S -. "hands the list to" .-> C
```

---

<a id="p_pack"></a>
### Box 4 · `prepare_packed_dataset.py → main()`

| | |
|---|---|
| 📍 **Where** | [`main` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L59-L171 "scripts/prepare_packed_dataset.py::main") · helpers [`choose_token_dtype` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L31-L35 "scripts/prepare_packed_dataset.py::choose_token_dtype"), [`save_split_indices` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L38-L56 "scripts/prepare_packed_dataset.py::save_split_indices") |
| 📞 **Called by** | you, once (README command uses `--max_seq_len 512 --max_examples 50000 --no_add_special_tokens`) |
| 🎯 **Purpose** | Pay the tokenization cost once; make training start instantly and use little RAM |
| ⚙️ **Computes** | for each JSONL line: `encode(text)` → skip if `< 2` or `> max_seq_len` tokens → append the IDs to `tokens.bin` as `uint16`, remember `offset`/`length` |
| ➡️ **Output → goes to** | the packed directory → [`PackedTokenDataset`](#t_packed) |

The core of the loop ([↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/prepare_packed_dataset.py#L118-L133 "scripts/prepare_packed_dataset.py::main@token_ids = tokenizer.encode..kept_examples += 1")):

```python
token_ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
if len(token_ids) < 2:            skipped_too_short += 1; continue
if len(token_ids) > args.max_seq_len: skipped_too_long += 1; continue
token_array = np.asarray(token_ids, dtype=token_dtype)   # uint16 because 8192 < 65 535
f_out.write(token_array.tobytes())                        # append, no padding
offsets.append(total_tokens)
lengths.append(len(token_array))
total_tokens += len(token_array)
```

| Helper | Computes | Why it matters |
|---|---|---|
| `choose_token_dtype(vocab_size)` | `uint16` if `vocab_size ≤ 65 535` else `uint32` | 2 bytes/token instead of 8 (`int64`) → 4× less disk and page-cache |
| `save_split_indices(...)` | shuffles `0…N-1` with `split_seed=42`, cuts at 99.5 % / 0.5 % / 0 % | the *same* stories are always val → val loss is comparable between runs |

<a id="f_packed"></a>
### Box 5 · The packed files

![packed layout](figures/03_packed_layout.png)

| File | dtype · shape | Meaning |
|---|---|---|
| `tokens.bin` | `uint16[total_tokens]` | every kept story's IDs, back to back |
| `offsets.npy` | `int64[num_examples]` | where story *k* starts in `tokens.bin` |
| `lengths.npy` | `int32[num_examples]` | how many tokens story *k* has |
| `train_idx.npy` / `val_idx.npy` / `test_idx.npy` | `int32[...]` | which story numbers belong to each split |
| `metadata.json` | — | dtype, counts, `add_special_tokens`, skipped counts … (also the marker that this *is* a packed dir) |

> [!NOTE]
> Numbers for the baseline run, derived from the checkpoint: one epoch = **3 017 optimizer steps × batch 16 ≈ 48 270
> training stories** (≈ 99.5 % of the ~48.5 K stories that survived the 512-token filter out of 50 000).

---

<a id="t_ds"></a>
### Box 14 · `create_lm_dataset(config, tokenizer, split, seed)`

| | |
|---|---|
| 📍 **Where** | [`scripts/train_model.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_model.py#L66-L86 "scripts/train_model.py::create_lm_dataset") · uses [`is_packed_dataset_dir` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/packed_dataset.py#L23-L26 "src/data/packed_dataset.py::is_packed_dataset_dir") |
| 📞 **Called by** | `train_model.main()` twice (`split="train"`, `split="val"`) |
| ⚙️ **Computes** | `data_path` is a directory with `metadata.json`? → `PackedTokenDataset` ; else → `LanguageModelingDataset` (JSONL) |
| ➡️ **Returns → goes to** | a `torch.utils.data.Dataset` → `create_dataloader` |

<a id="t_packed"></a>
### Box 15 · `PackedTokenDataset`

| | |
|---|---|
| 📍 **Where** | [`__init__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/packed_dataset.py#L40-L72 "src/data/packed_dataset.py::PackedTokenDataset.__init__") · [`__getitem__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/packed_dataset.py#L77-L86 "src/data/packed_dataset.py::PackedTokenDataset.__getitem__") |
| 📞 **Called by** | `create_lm_dataset` (construct) → the **DataLoader** calls `__getitem__(i)` *B* times per batch |
| ⚙️ **Computes** | `tokens[offset : offset+length]` → `int64` → **shift by one** |
| ➡️ **Returns → goes to** | `(input_ids, target_ids)`, each `(length-1,)` → `collate_fn` |

```python
def __getitem__(self, idx: int):
    example_idx = int(self.indices[idx])          # idx-th story OF THIS SPLIT
    start  = int(self.offsets[example_idx])
    length = int(self.lengths[example_idx])
    token_ids = np.asarray(self.tokens[start : start + length], dtype=np.int64)
    input_ids  = torch.from_numpy(token_ids[:-1].copy()).long()   # t0 … t(n-2)
    target_ids = torch.from_numpy(token_ids[1:].copy()).long()    # t1 … t(n-1)
    return input_ids, target_ids
```

> [!IMPORTANT]
> **The shift-by-one is the whole idea of a language model.** Position *t* of `input_ids` holds token *t*; position *t*
> of `target_ids` holds token *t+1*. So the model is asked, **at every position at once**, "what comes next?".
> One story of length *n* gives *n−1* training examples in a single forward pass (thanks to the causal mask, see
> [05](05_components.md#m_mask)).

<a id="t_jsonl"></a>
### Box 16 · `LanguageModelingDataset` (fallback for a raw `.jsonl` path)

| | |
|---|---|
| 📍 **Where** | [`class` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L16-L150 "src/data/dataset.py::LanguageModelingDataset") · [`_load_and_tokenize` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L80-L111 "src/data/dataset.py::LanguageModelingDataset._load_and_tokenize") · [`__getitem__` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L117-L150 "src/data/dataset.py::LanguageModelingDataset.__getitem__") |
| 📞 **Called by** | `create_lm_dataset` when `data_path` is a file |
| ⚙️ **Computes** | tokenizes **every** line in RAM (`list[list[int]]`), filters by length, shuffles with `split_seed`, slices by `split_ratio` |
| ➡️ **Returns** | identical `(input_ids, target_ids)` pairs → same downstream path |
| ⚖️ **vs. packed** | each Python `int` in a list costs ~28 B + 8 B pointer vs 2 B in `tokens.bin`; and it re-tokenizes on every start |

Other dataset helpers in [`dataset.py`](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py "src/data/dataset.py") — **not used by any script**:
[`TextDataset` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L153-L199 "src/data/dataset.py::TextDataset") (in-memory list of strings),
[`StreamingDataset` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L202-L264 "src/data/dataset.py::StreamingDataset") (re-reads the file up to line *idx* on every item → O(N) per access),
[`prepare_data` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataset.py#L268-L305 "src/data/dataset.py::prepare_data") (builds train/val/test in one call).

---

<a id="t_loader"></a>
### Box 17 · `create_dataloader(dataset, batch_size, shuffle, …)`

| | |
|---|---|
| 📍 **Where** | [`src/data/dataloader.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L69-L106 "src/data/dataloader.py::create_dataloader") |
| 📞 **Called by** | `train_model.main` — train loader (`shuffle=True`) and val loader (`shuffle=False`) |
| ⚙️ **Computes** | nothing yet — builds a `torch.utils.data.DataLoader` with `collate_fn` bound to `pad_token_id` |
| ➡️ **Returns → goes to** | the loader → stored in `Trainer`; `len(train_loader)` = batches per epoch → `total_steps` for the scheduler |

```python
collate = lambda batch: collate_fn(batch, pad_token_id=pad_token_id)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, collate_fn=collate, pin_memory=pin_memory)
```

`pin_memory=True` allocates the batch in page-locked host RAM so the copy to the GPU can be a direct DMA.

<a id="t_collate"></a>
### Box 18 · `collate_fn(batch, pad_token_id=0)`

| | |
|---|---|
| 📍 **Where** | [`src/data/dataloader.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L25-L66 "src/data/dataloader.py::collate_fn") |
| 📞 **Called by** | the DataLoader, once per batch, with a Python list of *B* `(input_ids, target_ids)` pairs |
| 🎯 **Purpose** | stories have different lengths; a GPU kernel needs one rectangle |
| ⚙️ **Computes** | `pad_sequence(..., batch_first=True, padding_value=0)` for inputs **and** targets; `mask = (input_ids != 0)` |
| ➡️ **Returns → goes to** | `input_ids (B,T)`, `target_ids (B,T)`, `attention_mask (B,T)` → [`Trainer.train_epoch`](07_training_loop.md#s_batch) |

![batch](figures/03_batch_shift_pad_mask.png)

*Made by calling the real `collate_fn` on 4 short sentences (`T` = longest − 1 = 11).*

**Why padding is harmless — three separate guards:**

| Where PAD (=0) appears | Who neutralises it | How |
|---|---|---|
| padded **keys** in attention | [`create_padding_mask`](05_components.md#m_mask) | score set to `−inf` → weight 0 |
| padded **targets** in the loss | [`LanguageModelingLoss`](07_training_loop.md#s_loss) | `cross_entropy(ignore_index=0)` |
| padded targets in accuracy | [`compute_accuracy`](07_training_loop.md#s_metrics) | `mask = targets != 0` |
| PAD row of the embedding table | `nn.Embedding(..., padding_idx=0)` | the *lookup* sends no gradient into row 0 (it still gets one through the tied `lm_head`) |

> [!NOTE]
> Padded *query* rows (the `PAD` positions themselves) still compute garbage outputs — that is fine because their
> targets are ignored. They never produce `NaN` because pads are always at the **end**: every padded row can still
> see the real tokens before it, so no softmax row is all `−inf`.

---

### Optional: `BucketBatchSampler` + `create_bucketed_dataloader` (`--bucketed`)

| | |
|---|---|
| 📍 **Where** | [`BucketBatchSampler` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L109-L167 "src/data/dataloader.py::BucketBatchSampler") · [`create_bucketed_dataloader` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/data/dataloader.py#L170-L210 "src/data/dataloader.py::create_bucketed_dataloader") |
| 📞 **Called by** | `train_model.main` when `--bucketed` / `use_bucketed_dataloader: true` (train loader only) |
| ⚙️ **Computes** | sorts all examples by length, cuts into batches of similar length, shuffles batches |
| 🎯 **Why** | less padding → fewer wasted FLOPs. Cost: `__init__` calls `dataset[i]` for **every** example once to read its length |

**Next:** what the model does with that `(B, T)` batch → [04 Model forward](04_model_forward.md)
