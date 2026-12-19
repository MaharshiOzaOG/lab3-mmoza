# `src/generation/generator.py` (435 lines)

Line numbers are for this file. Notation: B = batch, t = current length, V = vocab size (8192), z = logits vector for the next token (length V).

Contents: `TextGenerator` (20-262), `BeamSearchGenerator` (265-349, optional), `compare_sampling_strategies` (352), `test_generator` (393).

## The one idea
A decoder-only model is a function `z = f(x_1..x_t)` giving one score per vocabulary token for position t+1. Generation is a loop:
```
repeat: z = f(tokens);  pick token from softmax(z) (or argmax);  append;  stop at EOS or length limit
```
Everything in this file is "how to pick" (steps 2-5 below). The formula `P(next=i) = exp(z_i) / sum_j exp(z_j)` is the softmax.

---
## `TextGenerator.__init__` (line 33)
```
self.model = model; self.tokenizer = tokenizer; self.device = device; self.model.eval()
```
- Math: stores the function f, the maps encode/decode, and where tensors live. No numbers computed.
- `model.eval()` makes dropout the identity. Without it every step would randomly zero 10% of activations and results would be noisy.
- Callers: `compare_sampling_strategies` (line 371), `test_generator` (line 414), `scripts/generate_text.py`. NOT `standalone_inference.py`.
- Constructor args in order: model, tokenizer, device. A `BeamSearchGenerator` takes one more (`beam_width`, line 293).

## `generate` (lines 40-97): the public entry point
| Line | Code | Math / shape |
|---|---|---|
| 67 | `ids = tokenizer.encode(prompt, add_special_tokens=True)` | text -> `[BOS, t1..tk, EOS]`, a Python list of length k+2 |
| 71 | `torch.tensor([ids], device=...)` | (1, k+2). The extra bracket makes the batch dim |
| 73-77 | `if num_return_sequences > 1: input_ids.repeat(n, 1)` | Copies the row n times: (n, k+2). Each copy samples independently, which is why they differ |
| 81-88 | `_generate_tokens(...)` | Runs the loop, returns (n, k+2+m) with m <= max_new_tokens |
| 91-95 | `decode(ids.tolist(), skip_special_tokens=True)` per row | ids -> text. The returned text includes the prompt |
Returns a list of n strings. Note the prompt also ends with EOS here, the same quirk described in `standalone_inference.md`.

## `_generate_tokens` (lines 99-166): one decoding step, derived from the code
Tiny running example: V = 4, prompt gives `generated = [[1, 7, 3, 2]]` (t=4).

**Step 1. Forward (lines 128-129)**
```
logits, _ = self.model(generated)        # (B, t, V)
logits    = logits[:, -1, :]             # (B, V)
```
The model returns a score row for every position (position i predicts token i+1, thanks to the causal mask). Only the last row predicts the new token. Rows 0..t-2 are thrown away. Example: row t-1 = z = [2.0, 1.0, 0.5, -1.0].

**Step 2. Temperature (lines 133-134)**: `logits = logits / T` (skipped when T=1.0)
```
z' = z / T
```
With T = 0.5: z' = [4.0, 2.0, 1.0, -2.0]. Effect on the softmax:
```
T=1  : exp(z)  = [7.389, 2.718, 1.649, 0.368]  sum=12.124 -> p = [0.610, 0.224, 0.136, 0.030]
T=0.5: exp(z') = [54.60, 7.389, 2.718, 0.135]  sum=64.84  -> p = [0.842, 0.114, 0.042, 0.002]
```
Dividing by a small T stretches the gaps between scores, so the top token takes more mass (T -> 0 approaches argmax). A large T shrinks the gaps (T -> infinity approaches uniform). T=0 would divide by zero.

**Step 3. Top-k (lines 137-139, function at 168-191)**: keep k largest scores, set the rest to -inf
```
top_k_values, top_k_indices = torch.topk(logits, k)          # k biggest values and where they were
filtered = torch.full_like(logits, -inf)                      # start from all -inf
filtered.scatter_(dim=-1, index=top_k_indices, src=top_k_values)   # write the k values back at their original positions
```
Example, z' = [4, 2, 1, -2], k=2: topk gives values [4, 2], indices [0, 1]. Result `[4, 2, -inf, -inf]`.
Why -inf: `exp(-inf) = 0`, so those tokens get probability exactly 0 after softmax. `scatter_` is "filtered[i][index[i][j]] = src[i][j]".
Softmax of the survivors: exp = [54.60, 7.389], sum 61.99 -> p = [0.881, 0.119, 0, 0]. The mass is renormalised over the k survivors automatically, because softmax divides by the new sum.

**Step 4. Top-p / nucleus (lines 142-144, function at 193-233)**: keep the smallest set of top tokens whose probability reaches p
```
sorted_logits, sorted_idx = sort(logits, descending)          # best first
cum = cumsum(softmax(sorted_logits))                          # running total of probability
remove = cum > top_p                                          # True once total passes p
remove[..., 1:] = remove[..., :-1]; remove[..., 0] = False    # shift right by one
```
Example at T=1, p=0.9, p-vector sorted = [0.610, 0.224, 0.136, 0.030]:
```
cum            = [0.610, 0.834, 0.970, 1.000]
cum > 0.9      = [F,     F,     T,     T    ]
shift right    = [F,     F,     F,     T    ]   (first slot forced False)
```
The shift matters: the token that crosses the threshold (0.136, cum 0.970) is KEPT. Without the shift, the set could be empty when the top token alone exceeds p. The final scatter (lines 228-231) puts `-inf` back at the original token positions via `sorted_idx`. Kept: 3 tokens, dropped: token 3.
This is the only place in the repo where top-p is implemented, since `model.generate` skips it.

**Step 5. Choose (lines 146-154)**
```
do_sample:   probs = softmax(logits, -1);  next = multinomial(probs, 1)
greedy:      next = argmax(logits, -1, keepdim=True)
```
`multinomial` draws one index with chance equal to its probability: a random number u in [0,1) is placed on the cumulative scale. With p = [0.881, 0.119, 0, 0], u=0.5 gives token 0, u=0.95 gives token 1. `argmax` ignores probabilities and takes the biggest score, always token 0 here. Both give shape (B, 1).
Order of operations: temperature, then top-k, then top-p, then softmax. Changing the order changes the result. For example, top-p after temperature is computed on the sharpened distribution.

**Step 6. Append (line 159)**: `generated = torch.cat([generated, next_token], dim=-1)` gives (B, t) -> (B, t+1). Example `[[1,7,3,2]]` + `[[0]]` = `[[1,7,3,2,0]]`. Next iteration the model sees one more token.

**Step 7. Stop (lines 163-164)**: `if (next_token == eos_token_id).all(): break`. For B>1 sequences that already ended keep generating (no per-row freeze) until all emit EOS in the same step, or `max_new_tokens` is reached. `eos_token_id` comes from the tokenizer here, while `model.generate` takes it from the config. Both are 2.

Cost: the loop runs the whole model on all t tokens each step. Total work is about sum over steps of (t0 + s), i.e. quadratic in length, with attention itself quadratic per step. This is what a KV cache removes.

## Context window (what is NOT here)
There is no cropping. The model's position table has `max_seq_len = 512` rows. If t exceeds it, the forward fails. Crop line to add: `generated[:, -max_seq_len:]` as the argument to `self.model(...)` at line 128. Keep the full `generated` for output. With sinusoidal encodings the positions inside the window restart at 0, so the model sees a sliding window and forgets older text.

## `generate_batch` (lines 235-262)
Loops over prompts and calls `generate` one by one. No padding math, no batching speedup. `results.extend(...)` flattens the lists.

## `BeamSearchGenerator` (OPTIONAL, lines 265-348)
Keeps `beam_width` (=5) partial sequences with a score = sum of log-probabilities.
```
log_probs = log_softmax(z)                      # log p_i = z_i - log(sum_j exp z_j)
candidate score = score_so_far + log p_i        # product of probabilities becomes a sum of logs
ranked by  score / len**length_penalty          # line 335
```
Example, beam_width=2. Beams A (score -1.0) and B (score -1.5). Token log-probs for A: [-0.2, -1.2]; for B: [-0.3, -2.0]. Candidates: A+0 = -1.2, A+1 = -2.2, B+0 = -1.8, B+1 = -3.5. Keep the top 2: A+0 and B+0. (Lengths are equal here so the length penalty doesn't reorder.)
Differences from `TextGenerator`: no temperature/top-k/top-p, one forward pass per beam per step (slow), no EOS freezing per beam (the stop test is "all beams just emitted EOS"), returns a single string. No caller in the repo uses it except `scripts/generate_text.py`.

## `compare_sampling_strategies` (line 352) and `test_generator` (line 393)
Demo helpers. They run the six settings (greedy, T=0.7, T=1.5, top-k 50, top-p 0.9, top-k+top-p) and print. `test_generator` builds a tiny model from `CharacterTokenizer` and `get_small_config()`. It has random weights, so its text is gibberish by design.

## Who calls what
```
scripts/generate_text.py -> TextGenerator(...).generate / BeamSearchGenerator / compare_sampling_strategies
src/__init__.py:12       -> re-exports TextGenerator
standalone_inference.py  -> not used (calls model.generate instead)
```

## Differences from `model.generate` (language_model.py:218)
| | `TextGenerator` | `model.generate` |
|---|---|---|
| temperature guard | skips if T==1 | always divides |
| top-k | exact k via scatter | threshold `logits < kth_value`, so ties at the k-th score keep extra tokens |
| top-p | implemented | `pass` (ignored) |
| EOS id | tokenizer | config |
| text I/O | prompt string in, strings out | token ids in/out |

## PLACEHOLDERS (not implemented; do not build yet)
- [ ] Context window cropping (line 128)
- [ ] KV cache
- [ ] Repetition penalty / min-p / stop strings (between steps 2 and 3)
- [ ] Per-row EOS freezing for batches
- [ ] RAG: build `prompt` from retrieved text before line 67
- [ ] Reasoning: sampled "thought" tokens before the answer, plus a stop string
- [ ] Streaming generation (yield each token)

## Training notes (PLACEHOLDER)
Training never calls this file. It computes cross-entropy `-log softmax(z)[target]` on every position at once (teacher forcing). Generation is the same softmax used one position at a time. The training mirror should link back here.
