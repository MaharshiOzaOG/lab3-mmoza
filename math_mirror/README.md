# math_mirror

Same folder layout as the code, but each `.md` replaces the code with the math, derived line by line from the code.
This folder mirrors `src/`. `submission/src/components/` is a byte-identical copy of `src/components/` (checked with `diff -rq`).
Line numbers refer to `src/...` on `main` at the time of writing.

How to read one entry: **code line** -> **tensor op + shape** -> **equation** -> **tiny numbers**.
Notation: B = batch, T = seq_len, D = d_model, H = num_heads, d = head_dim = D/H, F = d_ff.

Written so far: `src/components/` (this PR). Other folders (data, generation, model, tokenizer) are in parallel PRs.
