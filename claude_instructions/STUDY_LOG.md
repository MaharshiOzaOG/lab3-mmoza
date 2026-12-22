# Study log (project code and LLM concepts only)

Keep appending each session. Where Maharshi got stuck is marked **Stuck**.
Matching `# [study]` comments are in the code files.

## Session 2026-12-20: walking through submission/standalone_inference.py

### Setup lines (L14-19)
- **L14 PACKAGE_DIR = Path(__file__).resolve().parent**
  `__file__` = this script. `resolve()` = absolute path (without it the path can be relative, so parent = "."). `parent` = the `submission/` folder.
  That folder is the anchor for `src/`, the config and the weights.
- **L17-19 imports from src**
  Importing from `src` runs `src/__init__.py` automatically, once. Then `src/model/__init__.py`. `config.py` is just a file (no init).
  L18-19 reuse what is already loaded (Python remembers loaded modules).
  Asked: why is `src.model` needed when the script imports `src.model.config`? Every package folder on the path runs its `__init__`.
- **Stuck:** the first explanation of the above was not clear; he needed a simpler one.
- **Dependency trap:** `tokenizers` 1.0 removed `trainers`, so the script crashes at L17. It works with 0.22.2 (uv.lock).

### Entry and main flow
- L229 calls `main()` at L165. `parse_args` reads the command-line inputs into `args`.
- `resolve_device`: "auto" gives "cuda" or "cpu". That string goes into `load_runtime(device)`. `model.to(device)` puts the model on the GPU.
- `load_runtime` is the key function: it loads the config, the checkpoint and the tokenizer.

### Tokenizer loading
- `load_tokenizer(path to tokenizer.json)` calls `detect_tokenizer_type`, which opens the JSON into a dict.
- `"char_to_id"` is not in our tokenizer.json, so the character branch is skipped.
- `model.type` is "BPE" (tokenizer.json ~L57) and `pre_tokenizer.type` is "ByteLevel" (~L44), so we get the byte-level BPE tokenizer.
- Character tokenizer = teaching baseline (one character = one token), not practical.
- Byte-level tokenizer = wrapper around Hugging Face's byte-level BPE.
- **Open question (next):** how byte-level BPE works internally.

### Confusions noted
- **Stuck:** chained `data.get("model", {}).get("type")` was hard to read (commas and brackets).
- **Stuck:** type hints like `device: str`, `Dict`, `Any` (explained as hints only; skipped for now).
- **Stuck:** the code highway's green "import cascade" boxes were unclear. Short file lists were added as comments in `src/__init__.py` instead.

### Tokenizer object being built (byte_bpe.py, loading.py)
- `ByteLevelBPETokenizer()` runs `__init__` (calls the parent's `__init__`, sets `self.tokenizer = None`, `self.token_to_id = {}`, ...). `self.x` = the object's own variable, assigned not declared (unlike C++).
- Then `tokenizer.load(path)`: `Tokenizer.from_file(path)` builds the Hugging Face engine, then `_sync_from_tokenizer()` copies its vocab and special-token ids into our own variables.
- Only `__init__` and `load` are used here (not train/encode/decode yet).
- **Stuck:** `self.tokenizer: Tokenizer | None = None`. The `: Tokenizer` part is only a label. `self.tokenizer` is NOT our object: it is a separate Hugging Face `Tokenizer` held inside it and does the real work. Our object = the wrapper; `self.tokenizer` = the engine inside.
- tokenizer.json cannot hold comments (JSON would break), so the comments in `loading.py` name the keys it reads ("model"/"type" ~L57, "pre_tokenizer"/"type" ~L44).

### load() and _sync_from_tokenizer (byte_bpe.py)
- `Tokenizer` comes from the Hugging Face `tokenizers` library (not PyTorch). Its methods show only `pass` in the editor because that file is a signature list; the real code is compiled (Rust). No need to go inside the library.
- `load(path)`: `Tokenizer.from_file(path)` reads tokenizer.json and builds the engine, stored in `self.tokenizer`. Then `_sync_from_tokenizer()`.
- `_sync_from_tokenizer`: `get_vocab()` gives `{token: id}`; copied into `self.token_to_id`; the loop over `vocab.items()` builds the flipped table `self.id_to_token = {id: token}`; then it looks up the special token ids (pad, bos, eos, unk).
- `load_tokenizer` (loading.py) creates the object, calls `load()`, and returns the ready tokenizer to `load_runtime`.
- **Stuck:** `dict(...)` and `for a, b in d.items()`.
- **Preference:** he dislikes diving into library internals; keep to our own code.

### Ongoing sticking point: object inside an object
- In loading.py, `tokenizer = ByteLevelBPETokenizer()` is our wrapper (outer box). `tokenizer.load(path)` runs load() on that same object; inside, `self` = that object.
- `__init__` only makes an empty slot (`self.tokenizer = None`). `load()` creates the Hugging Face `Tokenizer` object and puts it in the slot (inner box).
- **Stuck (long-running):** which object is which, and where each is created. Use the car / engine picture.

(Note: comments live only in submission/. Root src/ is untouched.)

### Asked again / approach
- Asked again what `_sync_from_tokenizer` does (short version: it copies the Hugging Face tokenizer's vocab into our own variables and looks up the special-token ids).
- Asked how to approach the codebase without reading every line. Two-pass plan: (1) follow the data and shapes end to end; (2) go deep only on the math blocks, skim the plumbing.

### Checkpoint (best_model.pt, load_runtime)
- Can't be read in the editor (binary file). `torch.load` gives a dict. Top-level keys include `model_state_dict` (the learned weights), `optimizer_state_dict`, `model_config`, `epoch`, `global_step`, `best_val_loss`.
- `load_runtime` picks `model_state_dict`, builds the model from the config, then `load_state_dict(..., strict=True)` fills it. Known issue: this checkpoint is 256-d / 4 layers but model_config.json says 384-d / 6 layers, so strict loading fails (see repo facts).

### TransformerLanguageModel.__init__ (src/model/language_model.py L51)
- Asked "what is happening in init?". Parts, in order: keep config; token embedding (8192 x 384 table); positional encoding ("sinusoidal" in our config); stack of 6 decoder layers; final norm ("layernorm"); output head lm_head (384 -> 8192); tied weights (head reuses embedding table); `self.apply(self._init_weights)` (currently only `pass`).
- Comments are on those lines. Note the code paths for "rope"/"learned" are still TODO stubs (set None); not used by our config.

### nn.Dropout vs nn.Embedding (components/positional.py L46)
- Asked: does `nn.Dropout` create a matrix like `nn.Embedding`? No: Dropout has no weights; it only stores the probability (0.1). In training only, it randomly zeroes ~10% of the numbers passing through. Embedding owns a learned table, which is why that one is a matrix.

### Sinusoidal positional encoding setup (components/positional.py L50-54)
- L50 `pe = torch.zeros(max_len, d_model)`: an empty grid of zeros, 512 rows (positions) x 384 columns (d_model) with our config. Filled in later by sin/cos.
- L54 `position = torch.arange(max_len).unsqueeze(1)`: `arange(512)` gives the list 0, 1, 2, ..., 511 with shape (512,). `unsqueeze(1)` turns it into a column with shape (512, 1), one row per position, so it can later be multiplied across the 384 columns.

### unsqueeze and div_term (components/positional.py L54, L60)
- `unsqueeze(1)` adds a size-one axis at index 1: shape (512,) becomes (512, 1).
- L60 `div_term[i] = exp(2i * (-ln 10000 / d_model)) = 1 / 10000^(2i/d_model)`, for i = 0..191. `arange(0, d_model, 2)` gives the even numbers 2i, so the shape is (192,) with d_model = 384.

### Sinusoidal fill as a C++ loop (components/positional.py L61-66)
- `pos` = rows (one per token, 0..511). `i` = columns, the even ones (0, 2, ..., 382): sin goes in column i, cos in column i+1.
- `for pos in 0..max_len: for i in 0..d_model step 2: div = exp(i * (-ln(10000)/d_model)); angle = pos * div; pe[pos][i] = sin(angle); pe[pos][i+1] = cos(angle)`.
- He asked for this as a C++-style loop; the PyTorch lines do the same thing for all rows and columns at once.
- He found the first comment layout unreadable (crammed). Redone: one statement per line, indented, in its own aligned column.
