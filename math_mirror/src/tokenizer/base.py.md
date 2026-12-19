# `src/tokenizer/base.py`: the contract + character tokenizer

Two classes. `BaseTokenizer` = the shape every tokenizer must have. `CharacterTokenizer` = the simplest working one.
Worked example corpus: `["to be or not to be"]` (real output of the code, run for this doc).

## BaseTokenizer.__init__ (constructor)
```
self.vocab = {}            # token string -> id
self.inverse_vocab = {}    # id -> token string
self.special_tokens = {}   # {"pad_token_id":..,"bos_token_id":..,...}
```
Three empty dicts. Subclasses fill them. The abstract methods (`train, encode, decode, save, load`) just force subclasses to define them.

## The properties (read these, they are what the rest of the repo calls)
- `vocab_size` = `len(self.vocab)`. This is **V**, the number of rows of the embedding matrix and the width of the output logits.
- `pad_token_id` = `special_tokens.get("pad_token_id", 0)`, `bos` default 1, `eos` default 2, `unk` default 3. The defaults only apply if the dict lacks the key.
- `encode_batch` / `decode_batch`: a list comprehension that loops `encode` / `decode`. No vectorisation.

## CharacterTokenizer
### constructor
`super().__init__()` then `char_to_id = {}`, `id_to_char = {}`.

### train(texts)
1. `chars` = set of every character seen.
2. `vocab_list = ["<PAD>","<BOS>","<EOS>","<UNK>"] + sorted(chars)`
3. `char_to_id = {tok: position}`, so specials take ids 0-3 and chars follow in sorted (Unicode code point) order.
4. `special_tokens = {pad:0, bos:1, eos:2, unk:3}`; `vocab = char_to_id`; `inverse_vocab = id_to_char`.

Result on `"to be or not to be"` (distinct chars: space b e n o r t):
```
<PAD>0 <BOS>1 <EOS>2 <UNK>3  ' '4 b5 e6 n7 o8 r9 t10      V = 11
```

### encode("to be", add_special_tokens=True)
For each char: `char_to_id.get(char, unk_id)`, then wrap `[bos] + ids + [eos]`.
```
text:  t   o  ' '  b   e
ids:  10   8   4   5   6       -> [1, 10, 8, 4, 5, 6, 2]
```
Unseen char (`"to bz"`, z unseen): `z` -> 3 -> `[1,10,8,4,5,3,2]`. The information is lost; decode cannot recover z.

### decode(ids, skip_special_tokens=True)
`special_ids = set(special_tokens.values())` = {0,1,2,3}. Loop: skip ids in that set, else `id_to_char.get(id,"<UNK>")`, then `"".join`.
`[1,10,8,4,5,6,2]` -> drop 1 and 2 -> `t,o,' ',b,e` -> `"to be"`.
Gotcha: because id 3 (`<UNK>`) is in `special_ids`, unknown chars silently vanish on decode.

### save / load
JSON with `char_to_id`, `id_to_char` (keys converted to `int(k)` on load, because JSON keys are always strings), `special_tokens`. Note `load` does not restore the exact dict identity, only values.

## What the number means to the model
`ids` goes into `nn.Embedding(V, d_model)` at `src/model/language_model.py:58`. In lookups, `x_t = E[id_t]`: row `id_t` of an `V x d_model` matrix. Equivalent: one-hot row vector `e_id` (length V, a 1 at position id) times E gives `e_id · E = E[id]`.
For `[1,10,8,4,5,6,2]` the model sees 7 rows picked from E: rows 1,10,8,4,5,6,2.

## Callers (file:line)
- `encode`: `src/data/dataset.py:103, 175, 254, 295`, `src/generation/generator.py:67, 312`, `submission/standalone_inference.py:114`
- `decode`: `src/generation/generator.py:94, 346`, `standalone_inference.py:134-135`, `src/data/dataset.py:340-341`
- `eos_token_id` (stop test): `src/generation/generator.py:163, 342`
- `pad_token_id`: `src/data/dataloader.py:304`; `vocab_size`: `generator.py:407`, `scripts/generate_text.py:145`

## Where new functionality slots in
Anything that is "text <-> ints" and has no learned weights: a new subclass of `BaseTokenizer`. Anything that adds special tokens (system/user markers for RAG/chat): add to `train` (the specials list) and to `special_tokens`, keep the ids 0-3 stable (`ModelConfig.pad_token_id/eos_token_id` in `src/model/config.py:79,81` assume them).

## PLACEHOLDER
- [ ] Extra special tokens (chat roles, retrieval-context delimiters)
- [ ] Training note: the dataset code calls `encode(text)` once per example, so wrong BOS/EOS flags here shift every label. See `src/data/dataset.py:103`.
