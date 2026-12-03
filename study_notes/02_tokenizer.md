# 02 · Tokenizer: text ⇄ integer IDs

[← 01 Big picture](01_big_picture.md) · **02** · [03 Data pipeline →](03_data_pipeline.md) · [map](README.md#the-map)

> [!TIP]
> **Hardware analogy.** A tokenizer is an **encoder/decoder pair**, like an 8b/10b line code: it maps a
> variable-length stream of bytes to a stream of fixed-meaning symbols (IDs `0…8191`) and back, losslessly.
> The model never sees characters — only these 13-bit symbols.

![tokenization of a real sentence](figures/02_tokenization.png)

*Produced by the real tokenizer in [`tools/make_figures.py`](tools/make_figures.py). `␣` is the byte-level BPE
marker `Ġ` (= "this piece starts with a space").*

---

## 1. Where the tokenizer sits in the pipeline

```mermaid
flowchart LR
    J[("tokenizer .json<br/>vocab + 7 932 merges")] -->|"load_tokenizer()"| T(("tokenizer<br/>object"))
    T -->|"encode(text)"| P["prepare_packed_dataset.py<br/>(every story, once)"]
    T -->|".vocab_size, .pad/bos/eos_token_id"| C["ModelConfig + collate_fn"]
    T -->|"encode(prompt)"| G["TextGenerator / standalone"]
    G -->|"decode(ids)"| OUT["text on screen"]
```

| Who calls it | Method | Why |
|---|---|---|
| [`prepare_packed_dataset.main`](03_data_pipeline.md#p_pack) | `encode(text, add_special_tokens=False)` | turn every story into IDs **once**, offline |
| [`LanguageModelingDataset._load_and_tokenize`](03_data_pipeline.md#t_jsonl) | `encode(text, add_special_tokens=…)` | same, but in RAM at start-up (JSONL fallback) |
| [`train_model.main`](01_big_picture.md#t_main) | `.vocab_size`, `.pad_token_id`, `.bos_token_id`, `.eos_token_id` | size the embedding table / lm_head; pad value for batches; stop token |
| [`TextGenerator.generate`](08_generation.md#g_gen), [`standalone_inference`](08_generation.md#g_stand) | `encode(prompt, True)` then `decode(ids, True)` | prompt in, story out |

---

<a id="f_tok"></a>
### Box 3 · `english_bytebpe_8k.json`: the shipped tokenizer

| | |
|---|---|
| 📍 **Where** | [`assets/tokenizers/english_bytebpe_8k.json` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/assets/tokenizers/english_bytebpe_8k.json "assets/tokenizers/english_bytebpe_8k.json") (identical copy: `submission/tokenizer.json`) |
| 📞 **Read by** | [`load_tokenizer()`](#t_loadtok) in every script |
| 🧱 **Contents** | 4 special tokens + 256 single-byte tokens + **7 932 learned merges** = **8 192** IDs |

| ID | Token | Meaning | Used during training? |
|---:|---|---|---|
| 0 | `<PAD>` | filler so a batch is rectangular | yes — but every loss/metric **ignores** it |
| 1 | `<BOS>` | "beginning of sequence" | **no** (data packed with `--no_add_special_tokens`) |
| 2 | `<EOS>` | "end of sequence" / stop signal | **no** — see [⚠ finding F2](#eos-warning) |
| 3 | `<UNK>` | unknown | never produced: byte-level BPE can spell anything |

---

<a id="t_loadtok"></a>
### Box 10 · `load_tokenizer(path)` → `detect_tokenizer_type(path)`

| | |
|---|---|
| 📍 **Where** | [`load_tokenizer` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/loading.py#L29-L41 "src/tokenizer/loading.py::load_tokenizer") · [`detect_tokenizer_type` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/loading.py#L12-L26 "src/tokenizer/loading.py::detect_tokenizer_type") |
| 📞 **Called by** | `train_model.main`, `generate_text.main`, `prepare_packed_dataset.main`, `standalone_inference.load_runtime`, `quantization_bonus.main`, tests |
| 🎯 **Purpose** | One entry point that works for all three tokenizer file formats in the lab |
| ⚙️ **Computes** | opens the JSON, looks at its keys → picks a class → `tokenizer.load(path)` |
| ➡️ **Returns → goes to** | a `ByteLevelBPETokenizer` for our file → its IDs size the model ([`ModelConfig`](04_model_forward.md#t_mcfg)) |

```python
if "char_to_id" in data:                                   return "char"
if data["model"]["type"] == "BPE" and data["pre_tokenizer"]["type"] == "ByteLevel":
                                                           return "byte_bpe"   # ← our file
if "token_to_id" in data or "merges" in data:              return "bpe"
```

---

## 2. The three tokenizer classes (one interface)

```mermaid
classDiagram
    class BaseTokenizer {
        <<abstract>>
        +train(texts, vocab_size)
        +encode(text, add_special_tokens) list~int~
        +decode(ids, skip_special_tokens) str
        +save(path) / load(path)
        +vocab_size / pad_token_id / bos_token_id / eos_token_id
        +encode_batch() / decode_batch()
    }
    class ByteLevelBPETokenizer {
        wraps HuggingFace tokenizers.Tokenizer
        +_sync_from_tokenizer()
        +_find_token_id(*names)
    }
    class BPETokenizer {
        pure-Python teaching version
        +_tokenize_word(word)
        merges, merge_priority
    }
    class CharacterTokenizer {
        one ID per character
    }
    BaseTokenizer <|-- ByteLevelBPETokenizer : used by the baseline
    BaseTokenizer <|-- BPETokenizer
    BaseTokenizer <|-- CharacterTokenizer
```

| Class | Where | Used by the baseline? | Notes |
|---|---|:---:|---|
| `BaseTokenizer` | [`base.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/base.py#L11-L140 "src/tokenizer/base.py::BaseTokenizer") | (parent) | the properties `vocab_size`, `pad_token_id`… read `self.special_tokens` |
| **`ByteLevelBPETokenizer`** | [`byte_bpe.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L20-L123 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer") | ✅ | wraps the Rust HF `tokenizers` library — fast |
| `BPETokenizer` | [`bpe.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/bpe.py#L18-L311 "src/tokenizer/bpe.py::BPETokenizer") | — | readable version of the same algorithm; lower-cases + splits on `\w+` (loses punctuation/case) |
| `CharacterTokenizer` | [`base.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/base.py#L143-L265 "src/tokenizer/base.py::CharacterTokenizer") | — | used by `configs/small_model_tinyshakespeare_char.yaml` |
| `create_hf_bpe_tokenizer` | [`bpe.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/bpe.py#L315-L367 "src/tokenizer/bpe.py::create_hf_bpe_tokenizer") | — | helper; not referenced by any script |

---

<a id="p_tok_train"></a>
### Box 2 · `train_tokenizer.py → main()` + how BPE *learns* merges

| | |
|---|---|
| 📍 **Where** | [`scripts/train_tokenizer.py` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/scripts/train_tokenizer.py#L63-L187 "scripts/train_tokenizer.py::main") → [`ByteLevelBPETokenizer.train` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L62-L91 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.train") (or [`BPETokenizer.train` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/bpe.py#L45-L168 "src/tokenizer/bpe.py::BPETokenizer.train")) |
| 📞 **Called by** | you, optionally (the repo already ships the 8K tokenizer) |
| ⚙️ **Computes** | start from 256 byte symbols; **repeat**: count every adjacent pair in the corpus, merge the most frequent pair into a new symbol; stop at `vocab_size` |
| ➡️ **Returns → goes to** | `tokenizer.save(output_path)` → a JSON like Box 3 |

The teaching version shows the loop plainly ([`BPETokenizer.train` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/bpe.py#L112-L160 "src/tokenizer/bpe.py::BPETokenizer.train@for merge_idx in tqdm..word_splits[word] = new_split")):

```python
for merge_idx in range(num_merges):
    pair_freqs = defaultdict(int)
    for word, freq in word_freqs.items():          # count every adjacent pair
        split = word_splits[word]
        for j in range(len(split) - 1):
            pair_freqs[(split[j], split[j+1])] += freq
    best_pair = max(pair_freqs, key=pair_freqs.get) # most frequent pair wins
    merged_token = best_pair[0] + best_pair[1]
    vocab.append(merged_token)                      # new ID = next integer
    self.merges[best_pair] = merged_token
    ...                                             # rewrite every word with the merge applied
```

The first merges learned for our file are `h+e`, `Ġ+t`, `Ġ+a`, `Ġ+s`, `Ġ+w` — the most common byte pairs in TinyStories.

---

<a id="g_enc"></a>
### Box 56 · `encode(text, add_special_tokens=True)`

| | |
|---|---|
| 📍 **Where** | [`ByteLevelBPETokenizer.encode` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L93-L100 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.encode") |
| 📞 **Called by** | `prepare_packed_dataset.main` (with `False`), `TextGenerator.generate`, `BeamSearchGenerator.generate`, `standalone_inference`, `quantization_bonus` (all with `True`) |
| ⚙️ **Computes** | UTF-8 bytes → apply merges greedily by priority → IDs; then optionally wrap as `[1] + ids + [2]` |
| ➡️ **Returns → goes to** | `list[int]` → `torch.tensor([...])` → the model |

```python
def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
    token_ids = self.tokenizer.encode(text).ids
    if add_special_tokens:
        token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
    return token_ids
```

Real outputs (from the shipped tokenizer):

| Text | IDs | Pieces | Lesson |
|---|---|---|---|
| `Lily` | `[348]` | `Lily` | common name = one token |
| `␣Lily` | `[367]` | `ĠLily` | **a leading space makes a different token** |
| `lily` | `[79, 334]` | `l` `ily` | case matters |
| `unbelievable` | `[372, 69, 7686, 89, 1059]` | `un b elie v able` | rare word → several pieces |
| `café` | `[70, 2709, 131, 106]` | `c af Ã ©` | `é` is 2 UTF-8 bytes → 2 byte tokens (never `<UNK>`) |
| `Hello\nworld` | `[1476, 202, 90, 305, 327]` | `Hello Ċ w or ld` | newline is byte `Ċ` |

<a id="eos-warning"></a>
> [!WARNING]
> **Finding F2 — the prompt is fed to the model ending in `<EOS>`, a token it never saw during training.**
> The packed training data was built with `--no_add_special_tokens`, so IDs 1 and 2 never appear as inputs.
> But `TextGenerator.generate` and `standalone_inference` call `encode(prompt, add_special_tokens=True)`, so
> the last input token is `<EOS>`. Measured with the repo checkpoint, greedy, 40 tokens:
>
> | Prompt IDs | Output |
> |---|---|
> | `[BOS] Once upon a time [EOS]` (current code) | *Once upon a time. She was a big, and a big. She was very happy. She was very happy and…* |
> | `[BOS] Once upon a time` (EOS removed) | *Once upon a time, there was a little girl named Lily. She loved to play with her mom. One day…* |
>
> Also: since `<EOS>` never appears as a *target*, the model will practically never predict it, so the
> "stop on EOS" check in every generator never fires — generation always runs to `max_new_tokens`.
> Fix options are in [09 · Findings](09_extras_tests_findings.md#findings).

<a id="g_dec"></a>
### Box 64 · `decode(ids, skip_special_tokens=True)`

| | |
|---|---|
| 📍 **Where** | [`ByteLevelBPETokenizer.decode` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L102-L111 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer.decode") |
| 📞 **Called by** | `TextGenerator.generate`, `BeamSearchGenerator.generate`, `standalone_inference.generate_with_runtime`, `quantization_bonus.top_tokens` |
| ⚙️ **Computes** | drop IDs in `special_tokens.values()` (0, 1, 2, 3) → concatenate the byte strings → UTF-8 decode |
| ➡️ **Returns → goes to** | `str` → printed / put into the JSON report |

---

### `_sync_from_tokenizer()`: where `pad_token_id` etc. come from

[`_sync_from_tokenizer` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L46-L60 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer._sync_from_tokenizer") runs after `load()`/`train()`.
It copies the HF vocab into `token_to_id` / `id_to_token`, then looks up the special tokens **by name** with
[`_find_token_id` ↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/tokenizer/byte_bpe.py#L31-L44 "src/tokenizer/byte_bpe.py::ByteLevelBPETokenizer._find_token_id") (accepting alternative spellings such as
`<|im_start|>` so foreign tokenizers can be reused). The result, `special_tokens = {pad:0, bos:1, eos:2, unk:3}`,
is what every `tokenizer.pad_token_id` in the code returns.

**Next:** how those IDs are stored on disk and batched → [03 Data pipeline](03_data_pipeline.md)
