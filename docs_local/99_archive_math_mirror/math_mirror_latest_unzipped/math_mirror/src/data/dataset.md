# `src/data/dataset.py`: text -> ids -> (x, y)

Notation: `t` = token id list of one example, `n = len(t)`, `V` = vocab size, `PAD=0, BOS=1, EOS=2` (defaults in `tokenizer/base.py:93-105`; the char tokenizer sets them at base.py:183-185).

Running example (char-level, ids made up): `a=5, b=6, c=7`.
Text `"ab"` -> `[BOS, a, b, EOS] = [1, 5, 6, 2]`.

---
## Class `LanguageModelingDataset` (dataset.py:16): the one training actually uses on the raw-JSONL path

### Constructor (dataset.py:35-78): attributes, in order

| attribute | set at | value / shape |
|---|---|---|
| `data_path` | :44 | `Path` to a `.jsonl` file |
| `tokenizer` | :45 | object with `.encode(text, add_special_tokens=)` |
| `max_seq_len` | :46 | int, default 512, the **longest allowed example** (not a truncation length) |
| `split`, `split_seed`, `add_special_tokens` | :47-49 | "train"/"val"/"test", int or None, bool |
| `examples` | :53 | `list` of `list[int]`; first the whole corpus, then reassigned to just this split's slice |

Order of operations inside `__init__`:
1. `self.examples = self._load_and_tokenize()` (:53) builds the whole corpus in RAM.
2. `rng.shuffle(self.examples)` (:58-60) with `random.Random(42)`: the same permutation every run, so train/val/test never overlap between runs.
3. Slice (:65-77), math below.

### Split math (dataset.py:65-77)

```python
total = len(self.examples)
train_size = int(total * split_ratio[0])
val_size   = int(total * split_ratio[1])
val_end    = train_size + val_size
```
`int()` floors. With ratios `(0.9, 0.05, 0.05)` and `total = 21`:
`train_size = int(18.9) = 18`, `val_size = int(1.05) = 1`, `val_end = 19`.
- train = `examples[0:18]` (18), val = `examples[18:19]` (1), test = `examples[19:]` (**2**).

Test is `total - val_end`, the remainder, so flooring pushes the leftover into test. The three slices partition `[0, total)` exactly; nothing overlaps or is dropped. `split_ratio[2]` is never read.

**Gotcha:** each constructor call re-reads and re-tokenizes the whole file, then discards 2 of 3 splits. `train_model.py:238-239` builds train and val separately, so this happens twice. The packed path (packed_dataset.md) fixes that.

### `_load_and_tokenize` (dataset.py:80-111)

Per line of the file:
```python
data = json.loads(line)                      # line 94: str -> dict
text = data.get("text", "").strip()          # line 97
token_ids = self.tokenizer.encode(text, add_special_tokens=self.add_special_tokens)   # line 103
if len(token_ids) < 2 or len(token_ids) > self.max_seq_len: continue                  # line 106
```
Math: keep example iff `2 <= n <= max_seq_len`. `n >= 2` is needed because `x` and `y` each have length `n-1 >= 1`. Long examples are **dropped, not cut**.

Example, `max_seq_len = 4`: `"ab"` -> n=4 kept; `"abc"` -> n=5 dropped; `""` skipped at the `.strip()` check.

### `__len__` (:113) -> `len(self.examples)`.

### `__getitem__(idx)` (dataset.py:117-150): **the shift**

```python
input_ids  = token_ids[:-1]     # line 141
target_ids = token_ids[1:]      # line 144
```
For `t = [1, 5, 6, 2]` (n=4):

| i | 0 | 1 | 2 |
|---|---|---|---|
| x_i | 1 (BOS) | 5 (a) | 6 (b) |
| y_i | 5 (a) | 6 (b) | 2 (EOS) |

Read down a column: "given BOS predict a", "given BOS,a predict b", "given BOS,a,b predict EOS". Because attention is causal, one forward pass trains all `n-1` predictions at once.
Output: two 1-D `torch.long` tensors of length `n-1` (:147-148). BOS is never a target; EOS is never an input.

---
## Class `TextDataset` (dataset.py:153)

Same `(x, y)` math, but from an in-memory `list[str]`, no split, no JSON.
Constructor attributes: `tokenizer`, `max_seq_len`, `examples: list[list[int]]` (:166-183).
Difference to know: `self.tokenizer.encode(text)` (:173) relies on the tokenizer's **default** `add_special_tokens=True`. Used only by the self-tests (:327, dataloader.py:291). Not used in training.

## Class `StreamingDataset` (dataset.py:202)

Constructor stores `data_path`, `tokenizer`, `max_seq_len`, and `num_examples` = line count (:226-232), optionally capped by `max_examples`. No tokens are held in RAM.
`__getitem__` (:240) re-opens the file and scans lines until line `idx`: cost O(idx) per item, so one epoch is O(N^2) reads. Same shift math.
Gotchas (read before reusing): `max_seq_len` is stored but never checked, so long lines are not dropped; `token_ids` is unbound if `idx >= file lines`; the file is opened without `encoding="utf-8"` at :228 but with it at :248. **Not used anywhere.**

## Function `prepare_data(data_path, output_path, tokenizer, max_examples)` (dataset.py:268)

For each JSONL line: `token_ids = tokenizer.encode(text)`, collect into a list, `json.dump` to `output_path`. Output math: `list[list[int]]`. No length filter, no split. Superseded by `scripts/prepare_packed_dataset.py`; nothing calls it.

## `test_dataset()` (dataset.py:309): smoke test only, builds a `CharacterTokenizer`, prints shapes. Not collected by a runner.

---
## Who calls this file

| caller | line | what |
|---|---|---|
| `scripts/train_model.py` | :24 import, :78 call | `LanguageModelingDataset(data_path, tokenizer, max_seq_len=config["model"]["max_seq_len"], split, split_ratio, split_seed, add_special_tokens)` |
| `scripts/train_model.py` | :75-76 | branch: if `data_path` is a packed dir, this class is **skipped** |
| `src/data/__init__.py` | :7 | re-export |

The configs (e.g. `configs/tiny.yaml:20`, `data_path: "output/packed/tinystories_tiny"`) point at packed dirs, so this class is the fallback path when `data_path` is a plain `.jsonl`.

## Where new functionality goes

- **Different label rule** (e.g. SFT loss only on the response): change the two lines :141/:144 or write a subclass of this class that also returns a loss mask. The sequence `x, y` is the single place labels are defined.
- **Longer-than-context docs** (chunk instead of drop): replace the drop at :106 with splitting `t` into windows of `max_seq_len`. This is the place Shakespeare-style long documents would enter.
- **PLACEHOLDER: RAG.** Retrieved chunks are prepended to the text *before* `tokenizer.encode` (:103) at inference; for training with retrieval, build the augmented text in `_load_and_tokenize` before line 103. Not implemented.
- **PLACEHOLDER: SFT masking.** `format_sft_prompt` (sft_dataset.md) builds the prompt; loss masking of prompt tokens is not implemented anywhere.

## Training-path note
`(x, y)` from `__getitem__` goes to `collate_fn` (dataloader.md), then `trainer.train_epoch` (`src/training/trainer.py:116`) unpacks `(input_ids, target_ids, attention_mask)`.
