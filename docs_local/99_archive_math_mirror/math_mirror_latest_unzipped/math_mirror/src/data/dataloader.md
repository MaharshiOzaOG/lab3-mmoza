# `src/data/dataloader.py`: list of (x, y) -> rectangular batch (X, Y, M)

Notation: `B` = batch size, `n_b` = length of `x` for example b, `T = max_b n_b`, `PAD = pad_token_id` (0 by default).

## `collate_fn(batch, pad_token_id=0)` (dataloader.py:25): **the core of this file**

Input: a list of `B` pairs `(x_b, y_b)`, 1-D long tensors, `len(x_b) = len(y_b) = n_b`.

```python
input_ids  = [item[0] for item in batch]                       # line 47: list of B tensors
target_ids = [item[1] for item in batch]                       # line 48
input_ids_padded  = pad_sequence(input_ids,  batch_first=True, padding_value=pad_token_id)   # line 55
target_ids_padded = pad_sequence(target_ids, batch_first=True, padding_value=pad_token_id)   # line 58
attention_mask = (input_ids_padded != pad_token_id).long()                                   # line 64
return input_ids_padded, target_ids_padded, attention_mask                                   # line 66
```

Math: `X[b, j] = x_b[j]` if `j < n_b` else `PAD`; same for `Y`; `M[b, j] = 1 if X[b, j] != PAD else 0`.

Worked example. Two examples from the dataset.md/packed examples (`PAD=0, BOS=1, EOS=2`):
`(x_0, y_0) = ([1,5,6], [5,6,2])`, `(x_1, y_1) = ([1,7], [7,2])`, so `T = 3`:

```
X = [[1, 5, 6],      Y = [[5, 6, 2],      M = [[1, 1, 1],
     [1, 7, 0]]           [7, 2, 0]]           [1, 1, 0]]
shapes: (2, 3)            (2, 3)               (2, 3)
```

Padding goes on the **right** (pad_sequence appends). So position `j` of `X` and `Y` always refer to the same slot, and `M` marks which slots are real.

Two things worth being clear about:
1. `M` is derived from **inputs only** (`X != PAD`, line 64). Correct as long as the real text never contains id 0 (the tokenizers reserve 0 for PAD).
2. `Y` has `PAD` in the same slots. The loss ignores them with `ignore_index=pad_token_id` (`src/training/loss.py:65`), so
   `loss = -(1 / N) * sum over (b,j) with Y[b,j] != PAD of log softmax(logits[b,j])[Y[b,j]]`, `N` = number of real targets. Padding contributes **zero** to loss and gradient.
   Here `N = 3 + 2 = 5`, not `B*T = 6`.

Edge case: if a real target token equalled `PAD` it would be silently ignored; harmless while PAD is reserved.

How `M` is used downstream: `trainer.py:116-126` moves it to the device and calls `self.model(input_ids, attention_mask=attention_mask)`. The model builds its own padding mask (`language_model.py:178` uses `create_padding_mask(input_ids, pad_token_id)`), so the two agree because both come from `X != PAD`.

## `create_dataloader(dataset, batch_size=32, shuffle=True, num_workers=0, pad_token_id=0, pin_memory=True)` (dataloader.py:69)

```python
collate = lambda batch: collate_fn(batch, pad_token_id=pad_token_id)      # line 93: bind PAD into the one-arg function DataLoader needs
dataloader = DataLoader(dataset, batch_size=..., shuffle=..., num_workers=..., collate_fn=collate, pin_memory=...)   # line 97
```
What the returned loader does per iteration (this is PyTorch's logic, not in the file):
1. `shuffle=True`: draw a random permutation `pi` of `0..len(dataset)-1` each epoch.
2. Take `B` consecutive entries `pi[kB : (k+1)B]`, call `dataset[i]` for each -> list of `(x, y)`.
3. Call `collate` -> `(X, Y, M)`.
Number of batches: `ceil(len(dataset) / B)`; the last batch can be smaller (no `drop_last`).

Arguments to remember: `shuffle` = True for train, False for val (`train_model.py:229-243`); `pin_memory=True` page-locks CPU memory for faster GPU copy and is ignored/warned on CPU-only machines.
`lambda` as `collate_fn` is fine with `num_workers=0` but fails to pickle if you use multiprocessing with spawn (`num_workers>0` on Windows/macOS): if you hit that, replace it with `functools.partial(collate_fn, pad_token_id=...)`.

## Class `BucketBatchSampler` (dataloader.py:109): OPTIONAL

Goal: reduce padding waste by batching examples of similar length.

### Constructor (:124-141): attributes

| attribute | line | meaning |
|---|---|---|
| `dataset`, `batch_size`, `shuffle`, `drop_last` | :131-134 | stored args |
| `lengths` | :136-141 | list of `(index, n_x)` **sorted ascending by length** |

Building `lengths` calls `dataset[i]` for **every** example (:137-139): one full pass over the data at construction.

### `__iter__` (:143)
1. `indices` = example ids sorted by length (:145).
2. If `shuffle`: cut into consecutive blocks of `B` (:148-150), shuffle inside each block (:153) and shuffle the block order (:154), flatten (:155).
3. Yield consecutive slices of `B` ids (:157-160); skip a short last slice only if `drop_last`.

Example, lengths `[2, 3, 3, 5, 9, 9]`, `B=2`: sorted blocks `[ex0,ex1] [ex2,ex3] [ex4,ex5]` with lengths `(2,3) (3,5) (9,9)`; padded sizes `2,5,9` instead of up to `9,9,9` for random batches. Cost: batch composition is **fixed** (only order and within-block order shuffle), so batches repeat identically each epoch.

`__len__` (:162): `len(ds) // B` if `drop_last` else `ceil(len(ds)/B)`.

## `create_bucketed_dataloader(...)` (dataloader.py:170): OPTIONAL
Same as `create_dataloader` but passes `batch_sampler=BucketBatchSampler(...)` (:200-206) instead of `batch_size`/`shuffle`. (`DataLoader` forbids both together.) Selected by `config["training"]["use_bucketed_dataloader"]` or the CLI flag `--bucketed` (`train_model.py:159-160, 224-227`).

## `compute_dataset_stats(dataset)` (dataloader.py:214) and `print_dataset_stats` (:249)

Loops all examples, collects `n_x`, reports min, max, mean `= sum/len`, median `= sorted[len//2]`, and percentiles `p in {50,75,90,95,99}`: `sorted[int(len * p / 100)]` (:243-244). Example `lengths = [2,3,3,5,9,9]`: `p50 -> idx 3 -> 5`, `p99 -> int(5.94)=5 -> 9`. For diagnostics (choosing `max_seq_len`, `batch_size`); not called by training. Note `p100`-style indexing can overflow only if `p=100`, which is not in the list.

## `test_dataloader()` (dataloader.py:273): manual smoke test with a char tokenizer; not run automatically.

## Who calls this file

| caller | line | what |
|---|---|---|
| `scripts/train_model.py` | :23 import | `create_bucketed_dataloader, create_dataloader` |
| `scripts/train_model.py` | :225-235 | train loader: `train_loader_fn(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True, num_workers=..., pad_token_id=tokenizer.pad_token_id)` |
| `scripts/train_model.py` | :237-243 | val loader: `create_dataloader(..., shuffle=False, ...)` |
| `src/training/trainer.py` | :116, :195 | iterates the loader and unpacks `(input_ids, target_ids, attention_mask)`. The trainer never imports `src.data`: it just receives a loader |
| `src/data/__init__.py` | :9-16 | re-export |

## Where new functionality goes
- **Different batch content** (e.g. a retrieval context per example, a loss mask): add a 4th tensor in `collate_fn` (line 66), then the trainer's two unpack sites (`trainer.py:116, 195`) must change.
- **Token-budget batching** (fixed tokens per batch instead of fixed examples): extend `BucketBatchSampler.__iter__`.
- **PLACEHOLDER: packing multiple documents into one `T`-length row** (no padding at all). Needs a block-diagonal attention mask; not implemented.
- **PLACEHOLDER: RAG.** Retrieved text becomes part of `x` before tokenization; the collator needs no change unless you want to mask the retrieved context out of the loss (see the loss-mask idea above).
