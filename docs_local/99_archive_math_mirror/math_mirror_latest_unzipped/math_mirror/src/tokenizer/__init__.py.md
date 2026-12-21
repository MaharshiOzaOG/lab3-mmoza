# `src/tokenizer/__init__.py`: what it does

## What the file does
It runs once, the first time anything does `import src.tokenizer` or `from src.tokenizer import X`.
It has no logic. It copies names up from the submodules so callers can skip the filename:

| Line | Code | Effect |
|---|---|---|
| 7 | `from .base import BaseTokenizer, CharacterTokenizer` | `src.tokenizer.CharacterTokenizer` works |
| 8 | `from .bpe import BPETokenizer, create_hf_bpe_tokenizer` | |
| 9 | `from .byte_bpe import ByteLevelBPETokenizer` | **imports the HF `tokenizers` library at import time** |
| 10 | `from .loading import detect_tokenizer_type, load_tokenizer` | |
| 12-20 | `__all__ = [...]` | only controls `from src.tokenizer import *` |

`.` means "this package". `.base` = `src/tokenizer/base.py`.

## Gotchas
- Line 9 means `import src.tokenizer` fails if `tokenizers` is not installed, even if you only wanted `CharacterTokenizer`.
- `src/__init__.py:10` does `from .tokenizer import BPETokenizer, CharacterTokenizer`. It does NOT export `ByteLevelBPETokenizer` or `load_tokenizer` at the top level. Use `from src.tokenizer.loading import load_tokenizer` (what every script does) or `from src.tokenizer import load_tokenizer`.
- `standalone_inference.py:19`, and the scripts, import `src.tokenizer.loading` directly, which triggers this `__init__` first anyway.

## Callers (who imports what)
- `src/__init__.py:10`
- `scripts/generate_text.py:25`, `scripts/prepare_packed_dataset.py:28`, `scripts/download_sft_dataset.py:31`, `scripts/quantization_bonus.py:42`, `scripts/test_tokenizer.py:19`: `load_tokenizer`
- `scripts/train_tokenizer.py:19-21`: the three classes directly
- `lab3_submission_check/submission/standalone_inference.py:19`: `load_tokenizer`
- `src/generation/generator.py:399`, `src/data/dataset.py:313`, `src/data/dataloader.py:277`: `CharacterTokenizer` (inside demo `__main__` code)

## Where new functionality slots in
New tokenizer class (e.g. `tiktoken` wrapper, SentencePiece): new file `src/tokenizer/<name>.py`, subclass `BaseTokenizer`, then (1) add an import line here, (2) add to `__all__`, (3) add a branch in `detect_tokenizer_type` and `load_tokenizer` (`loading.py`), (4) add a `--tokenizer_type` choice in `scripts/train_tokenizer.py`.

## PLACEHOLDER: not implemented yet
- [ ] Extra tokenizer exports (tiktoken / SentencePiece)
- [ ] Chat-template or special-token registry (`<|user|>`, `<|assistant|>`) for RAG / reasoning prompts
