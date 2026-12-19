# Math mirror: `submission/src/model/__init__.py`

This file has no math. Its whole job is to decide what `from ...model import X` can see. (Your own `src/model` and `submission/src/model` are byte-identical, so everything here applies to both.)

## What the file does, line by line

| Line | Code | Meaning |
|---|---|---|
| 7 | `from .config import ModelConfig, get_small_config, get_medium_config, get_large_config, get_experiment_configs` | The `.` means "this package", so it loads `model/config.py` and copies those 5 names into the package namespace. |
| 8 | `from .language_model import TransformerLanguageModel` | Loads `model/language_model.py`. That file itself imports `..components`, so **importing `model` also imports every component**. |
| 10-17 | `__all__ = [...]` | Only affects `from model import *`. Normal imports ignore it. |

So after this file runs, both of these work and give the **same object**:

```python
from src.model import ModelConfig                 # short path, goes through this __init__
from src.model.config import ModelConfig          # long path, direct (standalone_inference.py uses this)
```

## The import chain (who pulls in whom)

```
src/__init__.py:9            from .model import TransformerLanguageModel, ModelConfig
        |
src/model/__init__.py        (this file)
   |-- config.py             (no project imports, only dataclasses/typing)
   `-- language_model.py     from ..components import (...)   <- line 308
            |
        src/components/__init__.py -> activation, attention, feedforward, normalization, positional, transformer
```

Rule of thumb: `model` depends on `components`; `components` never depends on `model`. If you ever add a feature and get a circular-import error, you broke this direction.

## Callers (who imports from `model`)

| File:line | Import | Why |
|---|---|---|
| `submission/src/__init__.py:9` | `from .model import TransformerLanguageModel, ModelConfig` | Re-exports the two main names at package top. |
| `submission/standalone_inference.py:17-18` | `from src.model.config import ModelConfig` / `from src.model.language_model import TransformerLanguageModel` | Inference: build config from JSON, build model, load weights. Bypasses this `__init__`. |
| `submission/src/generation/generator.py:398-399` | `from ..model.config import get_small_config`, `from ..model.language_model import TransformerLanguageModel` | Only inside `test_generator()`, a self-test. Normal generation receives an already built model. |
| `scripts/train_model.py:185,206` | builds `ModelConfig(...)` then `TransformerLanguageModel(model_config)` | Training: this is where `vocab_size` etc. come from the tokenizer. |

## Where new things plug in

- **New config option** (e.g. `rope_base`): add a field to `ModelConfig` in `config.py`, add it to `to_dict()`, validate in `__post_init__`. No change here.
- **New public helper** (e.g. `get_tiny_config()`): define it in `config.py`, then add it to the import on line 7 and to `__all__`.
- **New model class** (e.g. an encoder-decoder model): new file `model/encoder_decoder.py`, then one import line here. That is the only reason to touch this file.

## PLACEHOLDER: not implemented yet

- [ ] PLACEHOLDER: `from .language_model import ...` for a RAG wrapper or reasoning wrapper. Decide later, probably a new file in `model/`, exported here.
- [ ] PLACEHOLDER: export of a `from_pretrained(path)` loader that wraps what `standalone_inference.load_runtime` does (config JSON + `best_model.pt`).
