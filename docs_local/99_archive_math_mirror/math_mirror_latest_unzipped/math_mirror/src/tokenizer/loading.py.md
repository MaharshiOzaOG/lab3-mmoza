# `src/tokenizer/loading.py`: pick the right class for a JSON file

There is no constructor and no math. It is a 2-function factory. It exists because three tokenizer
types save three different JSON layouts, and every caller only has a path.

## `detect_tokenizer_type(path)`: read the JSON keys
Code reads the file with `json.load`, then checks in this order:

| Order | Test | Returns | Which file looks like this |
|---|---|---|---|
| 1 | `"char_to_id" in data` | `"char"` | `CharacterTokenizer.save` writes `char_to_id` |
| 2 | `data["model"]["type"]=="BPE"` AND `data["pre_tokenizer"]["type"]=="ByteLevel"` | `"byte_bpe"` | HF format. **Your `tokenizer.json`** |
| 3 | `"token_to_id" in data or "merges" in data` | `"bpe"` | hand-written `BPETokenizer.save` |
| else | | `ValueError` | |

Order matters: HF files also contain a key named `merges` (inside `model`), but at the top level there is no `merges`, so test 3 is only reached by the hand-made format.
Check on your file: top-level keys are `version, truncation, padding, added_tokens, normalizer, pre_tokenizer, post_processor, decoder, model`; `model.type` = `BPE`; `pre_tokenizer.type` = `ByteLevel` -> **`byte_bpe`**.

## `load_tokenizer(path)`
1. `detect_tokenizer_type`
2. `char` -> `CharacterTokenizer()`, `byte_bpe` -> `ByteLevelBPETokenizer()`, otherwise `BPETokenizer()`  (the constructor runs, giving an empty object)
3. `tokenizer.load(path)` fills it
4. returns it. Everything downstream uses only `.encode`, `.decode`, `.vocab_size`, `.pad/bos/eos_token_id`.

## Callers (file:line)
- `lab3_submission_check/submission/standalone_inference.py:65` (inference entry)
- `scripts/generate_text.py:133`, `scripts/prepare_packed_dataset.py:96`, `scripts/download_sft_dataset.py:49`, `scripts/quantization_bonus.py:187`, `scripts/test_tokenizer.py`

## Where new functionality slots in
Add another `if` in `detect_tokenizer_type` (before the `raise`) and another `elif` in `load_tokenizer`.

## PLACEHOLDER
- [ ] Detect by an explicit `"tokenizer_type"` field instead of guessing from keys
- [ ] Training note: `scripts/train_tokenizer.py` (not read in this pass) is the writer side of this file
