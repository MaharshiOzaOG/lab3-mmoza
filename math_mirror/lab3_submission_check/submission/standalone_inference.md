# `standalone_inference.py` (229 lines): the end-to-end inference script

Setup used in all numbers: `model_config.json` (V=8192, d=384, L=6, H=6, max_seq_len=512). See `CALL_GRAPH_INFERENCE.md` for the file:line call order.

The script has no classes and no constructor. It is glue: load three files, then run one loop in `model.generate`.

## 1. `load_runtime` (lines 60-96): which file becomes which math object

| Line | Code | Becomes |
|---|---|---|
| 65 | `load_tokenizer("tokenizer.json")` | The function `encode: text -> [ids]` and `decode: [ids] -> text` (BPE merge table, 8192 entries) |
| 66 | `ModelConfig.load("model_config.json")` | The hyperparameters d, L, H, d_ff, V, max_seq_len |
| 79 | `TransformerLanguageModel(model_config)` | The function shape: all parameters exist but hold random numbers |
| 68-80 | `torch.load(best_model.pt)`, `load_state_dict(strict=True)` | Fills every weight matrix (W_q, W_k, W_v, W_o, W1, W2, E, LayerNorm gains) with trained numbers. `strict=True` means any name/shape mismatch raises an error. |
| 82 | `model.eval()` | Sets dropout probability to 0 in effect. In eval mode `Dropout(x)=x`. Inference is therefore deterministic except for the sampling step. |

`best_model.pt` is not in this folder, but git tracks it as `submission/best_model.pt` at the repo root. `output.json` says the artifacts total 166,991,266 bytes. The 13,793,280 parameters in float32 are 55 MB. The rest is the 554 KB tokenizer and probably the checkpoint also storing optimizer state.

Parameter count check (what `count_parameters`, line 37, sums), with tied embeddings:
```
embedding E: 8192*384                                 = 3,145,728   (lm_head reuses this same matrix, counted once)
per layer: attention 4*(384*384+384)                  =   591,360
           FFN 384*1536+1536 + 1536*384+384           = 1,181,568
           two LayerNorms 2*(2*384)                   =     1,536
           per layer total                            = 1,774,464   x 6 = 10,646,784
final LayerNorm 2*384                                 =       768
total = 3,145,728 + 10,646,784 + 768                  = 13,793,280  OK (matches output.json)
```
The sinusoidal `pe` table is a buffer, not a parameter, so it is not counted.

## 2. `generate_with_runtime` (lines 99-149): the part that matters

### Line 114: `tokenizer.encode(prompt, add_special_tokens=True)`
Calls `byte_bpe.py:93`: `ids = [1] + bpe(prompt) + [2]`, i.e. `[BOS] ... [EOS]`.
Example: "Once upon a time," might become `[1, a, b, c, d, e, 2]`, so T0 = 7 (token count illustrative).
**The prompt ends with EOS (id 2).** The model then continues after an end-of-text token. The evidence is `output.json`: the generated text begins `Once upon a time,, there was...` with a doubled comma, because the model emits "," as its first new token.
Probably better: `add_special_tokens=True` for training, but at inference prepend only BOS. This is a behaviour change, so I left it as a note.

### Lines 115-119: choosing the decoding mode
```
input_ids = tensor([ids])                  shape (1, T0), dtype long
top_k_arg = top_k   if top_k > 0   else None
top_p_arg = top_p   if top_p < 1.0 else None
do_sample = (temperature != 1.0) or (top_k_arg is not None) or (top_p_arg is not None)
```
Truth table: with all defaults (T=1, top_k=0, top_p=1.0), `do_sample=False`, so **the default run is greedy** (argmax), not sampling. This matches `output.json`, where the text loops ("wanted to play with it, but she didn't want to play with it"), the classic greedy signature.
Setting only `--top_p 0.9` makes `do_sample=True`, but see section 3: the top-p filter is a `pass` in this path, so you get plain sampling at T=1.

### Lines 121-129: `model.generate(...)`
Under `torch.no_grad()` (no autograd graph, saves memory). The loop body is mirrored in `src/generation/generator.md` section "one decoding step". It runs on the whole sequence each time, with no cache.

### Lines 131-135: slicing and decoding
```
full_ids     = generated[0].tolist()            length T0 + n   (n <= max_new_tokens)
response_ids = full_ids[T0:]                    only the new tokens
```
`decode(skip_special_tokens=True)` removes ids {0,1,2} then merges bytes back to text. Because the EOS at the end of the prompt is also removed, the text prints as `prompt` + `response` with no visible gap.

## 3. Behaviours that fall out of the code (verified by reading, not by running)

1. **Default is greedy** (line 119, above).
2. **top_p is ignored here.** `model.generate` (language_model.py:271-274) has `if top_p is not None: pass`. `TextGenerator` (generator.py) does implement it. `scripts/generate_text.py` uses `TextGenerator`, so the two entry points differ.
3. **No context cropping.** The loop feeds the whole sequence. The `pe` buffer has 512 rows (`max_len=config.max_seq_len`). When T0 + n > 512, `x + self.pe[:, :t]` has shapes (1,t,384) + (1,512,384), which raises a size mismatch. The default `--max_new_tokens 64` keeps you far from the limit.
4. **temperature=0 divides by zero** (language_model.py:256 has no guard). Use `do_sample=False` for deterministic output instead.
5. **Seeding.** `maybe_set_seed` is called on lines 167 and 108 (same seed), so the second call just resets the RNG. Only matters when `do_sample=True`.
6. **Timing** (lines 172-190). `tokens_per_second = n / wall_time`. `wall_time` includes the first CUDA call warm-up. `output.json` reports 112.9 tok/s: 64 tokens / 0.567 s.

## 4. Worked mini-example: one CLI call
`--prompt "Hi" --max_new_tokens 3 --temperature 0.8`
```
encode            -> [1, h, 2]                         T0 = 3
do_sample         -> True (T != 1)
step 1: forward (1,3)->(1,3,8192) logits; take row 2; /0.8; softmax; draw id a   -> [1,h,2,a]
step 2: forward (1,4)->...; take row 3; ...                                      -> [1,h,2,a,b]
step 3: same                                                                      -> [1,h,2,a,b,c]
response_ids = [a,b,c]; decode -> text
```
The forward cost grows each step because the whole prefix is recomputed (no KV cache). That is what the KV-cache placeholder in `CALL_GRAPH_INFERENCE.md` section D would remove.

## PLACEHOLDER: options not implemented (do not build yet)
- [ ] `--top_p` honoured in the standalone path (route through `TextGenerator` or fill language_model.py:274)
- [ ] Context-window cropping to `max_seq_len`
- [ ] BOS-only prompt (no trailing EOS)
- [ ] `--num_return_sequences`, beam search flag
- [ ] RAG: retrieval before line 114 (see CALL_GRAPH_INFERENCE.md section D)
- [ ] Reasoning / stop strings
- [ ] Streaming output (print each token as produced)

## Training notes (PLACEHOLDER, filled by the training mirror)
The same `forward` runs in training, with the full-length logits (1,T,V) compared against the sequence shifted by one. At inference only `logits[:, -1, :]` is kept. `dropout` is on during training and off here.
