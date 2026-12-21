# `tokenizer.json` (HF format, loaded by `ByteLevelBPETokenizer.load`)

Same file as `lab3_submission_check/submission/tokenizer.json`. A saved copy of the trained tokenizer data; no code. (`assets/tokenizers/english_bytebpe_8k.json` is the other shipped one.)

## Top-level keys
| Key | Value in your file | Meaning |
|---|---|---|
| `added_tokens` | 4 entries ids 0-3: `<PAD> <BOS> <EOS> <UNK>`, `special:true` | the specials |
| `normalizer` | null | no lowercasing / unicode cleanup |
| `pre_tokenizer` | `ByteLevel`, `add_prefix_space:false`, `use_regex:true` | Steps A+B in `byte_bpe.py.md` |
| `post_processor` | null | nothing adds BOS/EOS here. The Python wrapper does it (`byte_bpe.py` encode) |
| `decoder` | `ByteLevel` | undo `Ġ -> space` |
| `model.type` | `BPE`, `unk_token:"<UNK>"`, `byte_fallback:false` | |
| `model.vocab` | 8192 entries `{token: id}` | id = embedding row |
| `model.merges` | 7932 entries `["Ġ","t"]`... in rank order | index in this list = merge rank |

Read it: `vocab["Ġbe"]=333`, `merges[73]=["Ġb","e"]` (that merge made `Ġbe`).

## Sanity arithmetic
`4 specials + 256 byte symbols + 7932 merges = 8192 = model_config.json vocab_size`. If these ever disagree, the embedding `nn.Embedding(vocab_size, d_model)` is the wrong size and ids index out of range.

## Who reads it
`standalone_inference.py:64-65` -> `load_tokenizer` -> `detect_tokenizer_type` (sees `model.type=="BPE"` and `pre_tokenizer.type=="ByteLevel"` -> `byte_bpe`) -> `ByteLevelBPETokenizer.load` -> `Tokenizer.from_file`.

## PLACEHOLDER
- [ ] Larger vocab (more merges) when scaling the model: must be retrained and `vocab_size` in the model config changed together (new embedding, can't reuse old weights)
- [ ] Training note: the tokenizer must be the exact same file for training and inference.
