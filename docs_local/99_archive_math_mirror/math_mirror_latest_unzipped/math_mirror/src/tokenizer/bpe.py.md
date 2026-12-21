# `src/tokenizer/bpe.py`: the hand-written teaching BPE

Not used by your `tokenizer.json` (that is `byte_bpe.py`). It is the readable version of the same idea.
Everything below is the real output of the code, run on `["to be or not to be", "to be to be"]`, `vocab_size=30`, `min_frequency=2`.

## Constructor
`super().__init__()` + four empty dicts:
`merges` {(a,b): "ab"}, `merge_priority` {(a,b): learning order}, `token_to_id`, `id_to_token`.

## train: the algorithm, derived from the code
1. `vocab` starts `["<PAD>","<BOS>","<EOS>","<UNK>"]`; special ids 0..3.
2. **Pre-tokenise**: for each text, `re.findall(r'\w+', text.lower())`. So: lowercased, only letters/digits/underscore, **punctuation and newlines are dropped**. Count words in `word_freqs`.
   Toy: `to`:3, `be`:3, `or`:1, `not`:1.
3. Characters set + `"</w>"` (end-of-word marker) appended sorted. Toy base vocab: `</w> b e n o r t` -> ids 4..10.
4. Each word -> `list(word) + ["</w>"]`: `be` -> `[b, e, </w>]`.
5. Loop `num_merges = vocab_size - len(vocab)` times:
   a. `pair_freqs[(a,b)] += word_freq` for every adjacent pair of every word.
   b. `best = max(pair_freqs, key=pair_freqs.get)` (ties -> first seen, dict order).
   c. stop if `pair_freqs[best] < min_frequency`.
   d. new token = `a+b`; append to vocab; `merges[best]=a+b`; `merge_priority[best]=merge_idx`.
   e. rewrite every word's split replacing the pair.
Toy trace:
```
merge 0: (t,o) count 3   -> "to"       words: [to, </w>] , [b,e,</w>] , [o,r,</w>] , [n,o,t,</w>]
merge 1: (to,</w>) 3     -> "to</w>"
merge 2: (b,e) 3         -> "be"
merge 3: (be,</w>) 3     -> "be</w>"
next best pair has count 1 < min_frequency 2 -> break   (so only 4 merges, not 19)
```
Final vocab (15 ids): `<PAD>0 <BOS>1 <EOS>2 <UNK>3 </w>4 b5 e6 n7 o8 r9 t10 to11 to</w>12 be13 be</w>14`.
`token_to_id`, `id_to_token` built by `enumerate(vocab)`. **Merged ids come in the order learned.**

## `_tokenize_word(word)`: apply the merges
Start `list(word)+["</w>"]`. Loop: list all adjacent pairs; keep those present in `self.merges`; pick `min(..., key=merge_priority)` (the earliest-learned); replace every occurrence; repeat until no pair is mergeable.
```
"to"  : [t,o,</w>] -> (t,o) prio0 -> [to,</w>] -> (to,</w>) prio1 -> [to</w>]
"be"  : [be</w>] similarly
"not" : [n,o,t,</w>]   no pair in merges -> stays 4 tokens: n o t </w>
```
This "earliest rank first" rule is the thing that makes encoding deterministic.

## encode
`re.findall(r'\w+', text.lower())` -> `_tokenize_word` each -> `token_to_id.get(tok, unk)` -> optional `[bos]+...+[eos]`.
`"To be or not"`: words to, be, or, not -> tokens `to</w> be</w> o r </w> n o t </w>` -> `[1, 12, 14, 8, 9, 4, 7, 8, 10, 4, 2]`.

## decode
Drop special ids, map ids -> tokens, `"".join(...)`, `.replace("</w>", " ")`, `.strip()`.
`[1,12,14,8,9,4,7,8,10,4,2]` -> `to</w>be</w>or</w>not</w>` -> `"to be or not"`.
**Lossy vs the byte version:** lowercase and punctuation are gone (`"To be, or not to be"` comes back as `"to be or not to be"`), a character not seen in training becomes `<UNK>` and is erased on decode.

## save / load
JSON with `token_to_id`, `id_to_token`, `merges` (tuple key written as `"a|||b"`), `merge_priority`, `special_tokens`. `load` splits on `"|||"` back to tuples. (Any token containing `|||` would break this.)

## `create_hf_bpe_tokenizer`
Utility. Builds an HF BPE with `Whitespace()` pre-tokenizer and returns the **raw HF `Tokenizer`**, not a `BPETokenizer` (the comment says the wrapper is unfinished). Not called by anything I found.

## Callers
`scripts/train_tokenizer.py:20,127+` (train, `--tokenizer_type bpe`), `load_tokenizer` fallback (`loading.py`), `src/__init__.py:10`.

## Where new functionality slots in
Improve pre-tokenisation (keep punctuation/case) at the two `re.findall` lines (train and encode must change together).

## PLACEHOLDER
- [ ] Finish or delete `create_hf_bpe_tokenizer` wrapper
- [ ] Training note: this class is not used for the shipped model; only `byte_bpe` matches `tokenizer.json`.
