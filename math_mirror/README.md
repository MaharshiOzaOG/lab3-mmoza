# math_mirror: tokenizer slice

Mirror of `src/tokenizer/` (identical to `lab3_submission_check/submission/src/tokenizer/`).
Each `.md` here sits at the same relative path as the code file it explains.
Code is NOT copied. Each method is re-derived from the code, line by line, with worked examples.

One running example everywhere: the Shakespeare line **`To be, or not to be`**.

Read order: `src/tokenizer/__init__.py.md` -> `loading.py.md` -> `byte_bpe.py.md` (the one your
`tokenizer.json` uses) -> `base.py.md` -> `bpe.py.md`. Then `tokenizer.json.md`.

**The whole tokenizer is one function:** `text -> list[int]` and back. Nothing else.
It has no weights and no gradients. The only link to the model is: `id` = a row number of
`nn.Embedding(vocab_size, d_model)` (`src/model/language_model.py:58`).

Sections marked `PLACEHOLDER` are for later, not implemented now.
