# `src/data/__init__.py`

## What the file is

Lines 7-16 import names from three sibling modules; lines 18-32 list the same names in `__all__`. There is no logic and no class.

```python
from .dataset import LanguageModelingDataset, TextDataset, StreamingDataset, prepare_data   # line 7
from .sft_dataset import format_sft_prompt                                                  # line 8
from .dataloader import (collate_fn, create_dataloader, BucketBatchSampler,
                         create_bucketed_dataloader, compute_dataset_stats,
                         print_dataset_stats)                                               # lines 9-16
```

Effect: after `import src.data`, you can write `src.data.create_dataloader` instead of `src.data.dataloader.create_dataloader`. The leading `.` means "this package". `__all__` only changes what `from src.data import *` brings in.

## Exports vs. what is actually used

| exported name | defined in | really imported by |
|---|---|---|
| `LanguageModelingDataset` | dataset.py:16 | `scripts/train_model.py:24`, used at :78 |
| `create_dataloader` | dataloader.py:69 | `scripts/train_model.py:23`, used at :227, :237 |
| `create_bucketed_dataloader` | dataloader.py:170 | `scripts/train_model.py:23`, used at :226 |
| `format_sft_prompt` | sft_dataset.py:6 | `scripts/download_sft_dataset.py:30` |
| `collate_fn` | dataloader.py:25 | only inside dataloader.py (:93, :200) |
| `TextDataset`, `StreamingDataset`, `prepare_data`, `BucketBatchSampler`, `compute_dataset_stats`, `print_dataset_stats` | | not imported anywhere outside `src/data` (only in each file's own test helpers) |

**Not exported** (the thing that confuses people): `PackedTokenDataset` and `is_packed_dataset_dir` from `packed_dataset.py` are not in this `__init__`. `train_model.py:25` bypasses the package and imports them directly with `from src.data.packed_dataset import ...`. Both styles work because `src/data/` is a package.

Also: every real caller imports with the full path (`src.data.dataloader`, `src.data.dataset`), so this `__init__` is a convenience, not on the critical path.

## Why importing `src.data` can be slow or break

Importing the package runs all three modules, which import `torch`. `packed_dataset` is not imported here, so `numpy` is not pulled in by the package itself.

## Where new things slot in

- A new dataset class: add `src/data/<name>.py`, add one import line next to line 7-8, add the name to `__all__`.
- **PLACEHOLDER: RAG retrieval.** Retrieval is not a Dataset. It would be a new module (e.g. `src/data/retrieval.py`) that turns `query -> top-k text chunks -> prompt string`, then the string goes through `tokenizer.encode` like any prompt. Export it here. Do not implement yet.
- Add `PackedTokenDataset` to the exports if you want a single entry point.
