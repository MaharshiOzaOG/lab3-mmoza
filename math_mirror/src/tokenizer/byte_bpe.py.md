# `src/tokenizer/byte_bpe.py`: the tokenizer your `tokenizer.json` uses

`ByteLevelBPETokenizer` is a thin wrapper. All the real encode/decode work happens inside the Hugging Face `tokenizers` library (compiled Rust). The wrapper's job: load the JSON, copy the vocab into plain dicts, add BOS/EOS, and drop special tokens on decode.
All numbers below come from running the real `tokenizer.json` (V = 8192, 7932 merges).

## Constructor
`super().__init__()` (three empty dicts) plus `self.tokenizer = None`, `token_to_id = {}`, `id_to_token = {}`.
Nothing is usable until `train()` or `load()` sets `self.tokenizer`; `encode`/`decode` raise `ValueError` if it is still `None`.

## `_sync_from_tokenizer` (runs after `load` and `train`)
1. `vocab = self.tokenizer.get_vocab()` -> `{token_string: id}`
2. `token_to_id = dict(vocab)`; `id_to_token = {id: token}` (inverted); `vocab`/`inverse_vocab` alias them.
3. `special_tokens` = for each of pad/bos/eos/unk, `_find_token_id(candidates..., default)`.

`_find_token_id`: first candidate string found in `token_to_id` wins; else `default`; else `KeyError`.
For your file: `<PAD>`->0, `<BOS>`->1, `<EOS>`->2, `<UNK>`->3. (They are listed in `added_tokens` in the JSON.) This matches `model_config.json`: `pad 0, bos 1, eos 2`.
Fallback names (`<|endoftext|>`, `<|im_start|>`, `<s>`) exist so that an outside tokenizer with other names also loads.

## The math: byte-level BPE, step by step
### Step A: every byte gets a visible symbol (pre_tokenizer = ByteLevel)
UTF-8 turns text into bytes 0-255. Each byte is mapped to one printable character so merges can be written as text. The base alphabet is exactly 256 symbols (`initial_alphabet=ByteLevel.alphabet()`, `train`). Important ones:
- space (byte 0x20) -> `Ġ` (U+0120), id **224**
- newline (0x0A) -> `Ċ`, id **202**
- ordinary printable ASCII maps to itself: `T`=55, `o`=82, `,`=15

IDs 0-3 are the specials, ids 4-259 are the 256 byte symbols (the first few are `! " # $ % &` = 4..9), ids 260-8191 are the merged tokens: 7932 merges = ids 260..8191. (4 + 256 + 7932 = 8192.)

Because every possible byte is in the alphabet, **nothing is ever unknown** (`<UNK>` never triggers for text).

### Step B: pre-split into chunks (regex, `use_regex: true`)
The text is split into pieces (words with their leading space, punctuation, newlines). BPE runs inside each piece independently, so merges never cross a word start.
`"To be, or not to be"` -> pieces `To`, `Ġbe`, `,`, `Ġor`, `Ġnot`, `Ġto`, `Ġbe`  (the space is glued to the **front** of the next word as `Ġ`; `add_prefix_space=false` so the first word `To` gets no `Ġ`).

### Step C: merges inside a piece
Start with one symbol per byte. Repeat: among all adjacent pairs, find those in the merge list (`model.merges`), take the one with the **smallest rank** (earliest learned = most frequent in training), join it. Stop when no pair is in the list. (Same rule as `BPETokenizer._tokenize_word`, see `bpe.py.md`, except no `</w>`.)

Real walkthrough from your merges file:
```
piece "Ġbe":   Ġ  b  e
  candidates: (Ġ,b) rank 10 ; (b,e) rank 678
  take rank 10:  Ġ+b -> Ġb         ->  Ġb  e
  candidates: (Ġb,e) rank 73
  take rank 73:  Ġb+e -> Ġbe       ->  Ġbe          id 333

piece "Ġnot":  Ġ  n  o  t
  candidates: (Ġ,n) 38 ; (n,o) 6276 ; (o,t) 54
  rank 38:  Ġ+n -> Ġn              ->  Ġn  o  t
  candidates: (Ġn,o) 236 ; (o,t) 54
  rank 54:  o+t -> ot              ->  Ġn  ot
  candidates: (Ġn,ot) rank 138
  rank 138: Ġn+ot -> Ġnot          ->  Ġnot         id 398

piece "To":    T  o      (T,o) rank 2265  ->  To      id 2525
```
Note the order is by rank, not left to right: in `Ġnot`, `Ġn+o` (rank 236) was possible, but `o+t` (rank 54) has the smaller rank so it merged first, which ruled `Ġn+o` out.

### Step D: token -> id
Look up the final strings in the vocab. The whole line:
```
text   : To   Ġbe   ,   Ġor   Ġnot   Ġto   Ġbe
ids    : 2525 333   15  748   398    269   333
```
(`Ġto` = 269, from merges `Ġ+t` rank 1 and `Ġt+o` rank 9. `Ġor` = 748.) The same word has the same id every time: `Ġbe`=333 both times.
A harder line, `"ROMEO:\nO, she doth teach"`:
```
R 53 | O 50 | M 48 | E 40 | O 50 | : 29 | Ċ 202 | O 50 | , 15 | Ġshe 338 | Ġd 281 | oth 782 | Ġteach 2353
```
All-caps names fall apart into single letters (no merges learned for `ROMEO`), so Shakespeare speaker tags cost many tokens; `Ċ`(202) is the newline, a token the model has to predict.

## encode(text, add_special_tokens=True)
```
token_ids = self.tokenizer.encode(text).ids       # steps A-D, done inside the library
if add_special_tokens: token_ids = [bos] + token_ids + [eos]
```
For `"To be, or not to be"`: `[1, 2525, 333, 15, 748, 398, 269, 333, 2]`  (9 ids; 7 tokens + BOS + EOS).
These 9 integers are what `generator.py:67` turns into a tensor.

## decode(ids, skip_special_tokens=True)
1. If skipping: `special_ids = set(special_tokens.values())` = {0,1,2,3}; remove those ids.
2. `self.tokenizer.decode(ids, skip_special_tokens=False)` (the wrapper already filtered, so library filtering is off).
3. Library: id -> string, concatenate, then reverse Step A (`decoder: ByteLevel`): `Ġ`->space, `Ċ`->newline, bytes -> UTF-8.
`[1,2525,333,15,748,398,269,333,2]` -> drop 1,2 -> `To`+`Ġbe`+`,`+`Ġor`+`Ġnot`+`Ġto`+`Ġbe` -> `"To be, or not to be"` (exact round trip: case, comma, spaces).
Per-token decode while generating: decoding a single id can give half a UTF-8 character (a multi-byte char split across tokens), shown as `�`.

## train(texts, vocab_size=8000, min_frequency=2)  (this is how the JSON was made)
1. `Tokenizer(models.BPE(unk_token="<UNK>"))`, pre_tokenizer `ByteLevel(add_prefix_space=False)`, decoder `ByteLevel()`.
2. `BpeTrainer(vocab_size, min_frequency, special_tokens=[PAD,BOS,EOS,UNK], initial_alphabet=256 byte symbols)`.
3. The library repeats: count all adjacent pairs over the corpus (word-weighted), merge the most frequent, record it as the next merge, until the vocab has `vocab_size` entries or the best pair count < `min_frequency`.
So merge **rank i** = "i-th most frequent pair at the time". Rank 0 is `h+e`, rank 1 `Ġ+t`, rank 6 `Ġt+he` -> `Ġthe`.
The wrapper does not do the counting; that is inside the library.

## save / load
`save`: `mkdir` of parent, then `Tokenizer.save(path)`. This is the format of `tokenizer.json` (see `../../tokenizer.json.md`). `load`: `Tokenizer.from_file` then `_sync_from_tokenizer`.

## Embedding link
The model's matrix `E` has shape `8192 x 384` (`model_config.json`). Token `Ġbe` (333) becomes `E[333]`, a length-384 vector; `,` (15) becomes `E[15]`. `lm_head` shares those weights (`tie_word_embeddings: true`), so a logit for token i is `h · E[i]`, i.e. the same row i that stood for that token on the input side.

## Callers (file:line)
- built by `load_tokenizer` (`loading.py`) and by `scripts/train_tokenizer.py:21,130+`
- used through `encode`/`decode` at the call sites listed in `base.py.md`

## Where new functionality slots in
- Different pre-split rules, normalisation (e.g. lowercase), post-processor: configure in `train()` before `train_from_iterator`.
- Extra special tokens: add to the `special_tokens=[...]` list in `train` (keeps ids 0-3 first) and to `_sync_from_tokenizer`.
- Anything needing the model to change: vocab size must equal `ModelConfig.vocab_size` (`src/model/config.py:55`; set from `tokenizer.vocab_size` in `generate_text.py:145`).

## PLACEHOLDER
- [ ] Chat / retrieval prompt formatting (special tokens + template) for RAG and reasoning
- [ ] Training note: during training the same `encode` output is shifted by one (inputs = ids[:-1], targets = ids[1:]) in `src/data/dataset.py`; see `03_data_pipeline.md` in `study_notes/`. The tokenizer is frozen while training.
