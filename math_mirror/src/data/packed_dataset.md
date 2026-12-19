# `src/data/packed_dataset.py`: same (x, y), read from a flat binary file

Idea: tokenize once (offline), store every example back-to-back in one array, and remember where each starts. Then `example i = tokens[offsets[i] : offsets[i] + lengths[i]]`.

## Disk layout (written by `scripts/prepare_packed_dataset.py`, read here)

Example corpus with two examples `[1,5,6,2]` and `[1,7,2]`:

| file | content | meaning |
|---|---|---|
| `tokens.bin` | `[1,5,6,2,1,7,2]` | all ids, flat, dtype uint16 if `vocab_size <= 65535` else uint32 (prepare script :31-35) |
| `offsets.npy` | `[0, 4]` | start index of each example (running sum of lengths: prepare :130-132) |
| `lengths.npy` | `[4, 3]` | `n` of each example |
| `train_idx.npy`, `val_idx.npy`, `test_idx.npy` | shuffled example numbers | which examples belong to which split |
| `metadata.json` | dict | `token_dtype`, `total_tokens`, `num_examples`, ... |

Invariant: `offsets[k+1] = offsets[k] + lengths[k]` and `total_tokens = sum(lengths)`.
Split indices (prepare script :38-55): `indices = shuffle(arange(N))` with seed 42, `train = indices[:int(N*r0)]`, `val = indices[int(N*r0) : int(N*r0)+int(N*r1)]`, `test = rest`. Same flooring math as dataset.md, default ratios `(0.995, 0.005, 0.0)`.

## `is_packed_dataset_dir(data_path)` (packed_dataset.py:23)

`Path.is_dir() and (dir/"metadata.json").exists()`: boolean test. Called at `scripts/train_model.py:75` to choose between this class and `LanguageModelingDataset`.

## Class `PackedTokenDataset` (packed_dataset.py:29)

### Constructor (:40-72): attributes

| attribute | line | type / shape |
|---|---|---|
| `data_dir` | :41 | `Path` |
| `split` | :42 | "train"/"val"/"test" (selects which `*_idx.npy`) |
| `metadata` | :48 | dict from JSON |
| `tokens` | :59 | `np.memmap`, shape `(total_tokens,)`, read-only: the OS pages data in on demand, nothing is loaded up front |
| `offsets` | :65 | memmapped int64, shape `(N,)` |
| `lengths` | :66 | memmapped int32, shape `(N,)` |
| `indices` | :67 | memmapped int32, shape `(len(split),)` |

Raises if the directory is invalid (:44) or `num_examples == 0` / `total_tokens == 0` (:53).

### `__len__` (:74) = `len(self.indices)`, the split size, **not** N.

### `__getitem__(idx)` (:77-86): three lookups, then the shift

```python
example_idx = int(self.indices[idx])                # line 78   split position -> example number
start  = int(self.offsets[example_idx])             # line 79
length = int(self.lengths[example_idx])             # line 80
token_ids = np.asarray(self.tokens[start:start+length], dtype=np.int64)   # line 82
input_ids  = torch.from_numpy(token_ids[:-1].copy()).long()               # line 84
target_ids = torch.from_numpy(token_ids[1:].copy()).long()                # line 85
```
Math: `idx -> k = split_idx[idx] -> t = tokens[off[k] : off[k]+len[k]] -> (t[:-1], t[1:])`.

Worked example, `train_idx = [1, 0]`, data above:
- `idx=0`: `k=1`, `start=4`, `length=3`, `t=[1,7,2]` -> `x=[1,7]`, `y=[7,2]`.
- `idx=1`: `k=0`, `start=0`, `length=4`, `t=[1,5,6,2]` -> `x=[1,5,6]`, `y=[5,6,2]`.

Why `np.int64` (:82) and `.copy()` (:84-85): the file stores uint16 but `nn.Embedding` needs int64 indices; `.copy()` detaches from the read-only memmap, which torch would warn about.

## Differences from `LanguageModelingDataset`

| | raw (`dataset.py`) | packed |
|---|---|---|
| tokenizes | every run | once, offline |
| RAM | all examples as Python lists | only touched pages |
| split | at load, per call | precomputed index files |
| `max_seq_len` filter | at load | at prepare time, stored in metadata (never re-checked here) |
| tokenizer needed at train load | yes (needed anyway for `pad_token_id`) | no |

Output of `__getitem__` is identical in form: two 1-D long tensors, length `n-1`.

## Who calls this file
- `scripts/train_model.py:25` imports `PackedTokenDataset, is_packed_dataset_dir`; `:76` constructs `PackedTokenDataset(data_dir=data_path, split=split)`.
- Not exported by `src/data/__init__.py`.
- Written-side partner: `scripts/prepare_packed_dataset.py` (this file never writes).

## Where new functionality goes
- **PLACEHOLDER: very large corpora / multi-GPU token-budget batching.** The natural extension is "sample random windows of `max_seq_len` from the flat `tokens` array" (the nanoGPT style). That would be a new class beside this one reading the same `tokens.bin`. Not implemented.
- **PLACEHOLDER: RAG index.** A retrieval corpus could use the same `tokens + offsets + lengths` trick (chunk = example), plus an embedding array of shape `(N, d)`. Not implemented.
