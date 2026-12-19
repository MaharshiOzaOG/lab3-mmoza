# Inference call graph (one run of `standalone_inference.py`)

Paths relative to `lab3_submission_check/submission/`. Numbers are line numbers.

Shapes use the shipped `model_config.json`: V=8192, d=384, L=6 layers, H=6 heads (head dim 64), d_ff=1536, max_seq_len=512, sinusoidal, pre-norm LayerNorm, tied embeddings (13,793,280 params, matches `output.json`).

## A. Startup (once)
```
main()                                   standalone_inference.py:165
 ├─ maybe_set_seed(seed)                 :22   (random, torch, cuda seeds)
 ├─ resolve_device("auto")               :29   cuda if available else cpu
 └─ load_runtime(device)                 :60
     ├─ load_tokenizer("tokenizer.json") :65 -> src/tokenizer/loading.py:29
     │    detect_tokenizer_type()         loading.py:12  (ByteLevel BPE -> "byte_bpe")
     │    ByteLevelBPETokenizer().load()  src/tokenizer/byte_bpe.py:121
     ├─ ModelConfig.load("model_config.json")  :66 -> src/model/config.py:165
     ├─ torch.load("best_model.pt")      :68   (file is in git: submission/best_model.pt, not in this folder)
     ├─ pick state_dict key              :70-75  model_state_dict | state_dict | raw
     ├─ maybe_strip_module_prefix()      :77 / :52  (DataParallel "module." prefix)
     ├─ TransformerLanguageModel(cfg)    :79 -> src/model/language_model.py:51   (builds embedding, PE buffer, 6 layers, final LN, lm_head)
     ├─ load_state_dict(strict=True)     :80   weights replace the random init
     └─ model.to(device); model.eval()   :81-82   eval() turns dropout OFF
```

## B. One generation request
```
generate_with_runtime()                          standalone_inference.py:99
 ├─ maybe_set_seed(seed)                         :108
 ├─ tokenizer.encode(prompt, add_special_tokens=True)   :114 -> byte_bpe.py:93
 │       ids = [BOS=1] + bpe(prompt) + [EOS=2]           (NOTE: EOS is appended to the prompt)
 ├─ torch.tensor([ids])  shape (1, T0)           :115
 ├─ flags: top_k 0->None, top_p 1.0->None        :117-118
 │         do_sample = (T!=1) or top_k or top_p  :119   (all defaults => do_sample=False => GREEDY)
 └─ model.generate(...)                          :122 -> src/model/language_model.py:218
     loop up to max_new_tokens times:            language_model.py:248
      ├─ self(generated)  == forward()           :251 -> :135        generated: (1, t)
      │    token_embedding(ids)                  :159                -> (1,t,384)
      │    pos_encoding(x)  (x + pe[:, :t])      :166 -> src/components/positional.py:78/91
      │    create_causal_mask(t)                 :171 -> src/components/attention.py:386   (1,1,t,t) lower-triangular
      │    for each of 6 layers:                 :191
      │       TransformerDecoderLayer.forward    :205 -> src/components/transformer.py:252
      │          norm1 -> MHA(q=k=v=normed, mask) :281-282 -> attention.py:181 (-> ScaledDotProductAttention :42)
      │          x = x + dropout(attn)           :283
      │          norm3 -> FFN                    :296-297 -> feedforward.py:67
      │          x = x + dropout(ffn)            :298
      │    final_norm(x)                         :209
      │    lm_head(x)                            :214                -> logits (1,t,8192)
      ├─ logits[:, -1, :]                        :252                -> (1,8192)  only the LAST position is used
      ├─ logits / temperature                    :256
      ├─ top-k threshold filter (if set)         :259-268
      ├─ top-p: `pass` (NOT IMPLEMENTED here)    :271-274
      ├─ softmax + multinomial  OR  argmax       :277-285
      ├─ torch.cat([generated, next_token])      :289   (1,t) -> (1,t+1)
      └─ stop if all next_token == EOS(2)        :293
 ├─ response_ids = full_ids[len(prompt ids):]    :132
 └─ tokenizer.decode(..., skip_special_tokens=True)   :134-135 -> byte_bpe.py:102  (drops ids 0,1,2 then BPE-decodes)
```

## C. Where `TextGenerator` fits
`src/generation/generator.py::TextGenerator` is the cleaner, fuller version (adds top-p, multi-sequence, `-inf` masking by scatter). **`standalone_inference.py` does not call it**; it calls `model.generate`. `scripts/generate_text.py` imports `TextGenerator`, `BeamSearchGenerator` and `compare_sampling_strategies`. `src/__init__.py:12` re-exports `TextGenerator`.

## D. Where new features slot in

| Feature | Insert at | Why |
|---|---|---|
| RAG | In `generate_with_runtime`, between `:112` and `:114`: `prompt = retrieved_chunks + question` before `encode`. Nothing below it changes. | The model only sees token ids; retrieval is just a longer prompt. Needs context cropping first (see below), since max_seq_len=512. |
| Context-window cropping (needed for RAG and long outputs) | At the top of the loop body, before the forward call: `generator.py:128` and `language_model.py:251`. Feed `generated[:, -max_seq_len:]`. | `pe` has only 512 rows, so t>512 breaks `x + pe[:, :t]` (shape mismatch). Today nothing crops. |
| KV cache | Inside `MultiHeadAttention.forward` (attention.py:181) plus a `past_kv` argument threaded through `forward` (language_model.py:135) and the loop. | Today every step recomputes all t positions. |
| Reasoning / chain-of-thought prompting | Same place as RAG (prompt building), plus a stop-string check next to the EOS check (`generator.py:163`, `language_model.py:293`). | It is still next-token prediction. |
| Repetition penalty, min-p, stop strings | Between temperature and top-k (`generator.py:133-134`). | They are all edits to the logits vector before softmax. |
| Fixing top-p in the standalone path | Replace the `pass` at `language_model.py:274`, or route standalone through `TextGenerator`. | See `standalone_inference.md`. |
