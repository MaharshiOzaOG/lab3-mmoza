# `src/components/transformer.py` (441 lines)

This file glues everything: one **decoder layer** = causal self-attention + FFN, each wrapped with norm + residual. The model stacks `num_layers` of these.

Implemented: `TransformerDecoderLayer` (self-attention path, `mha`, `layernorm`, `standard` FFN, both norm positions).
**Stubs**: `TransformerEncoderLayer` (whole class, all `None`), cross-attention lines, GQA / RMSNorm branches inside the decoder layer.
`visualize_causal_mask`, `test_transformer_layers` (324-441) are demos.

## Why "decoder-only" lives here
`use_cross_attention=False` is hard-coded by the model (`language_model.py:87`). With no encoder there is nothing to cross-attend to, so a layer is exactly: self-attention (causal) -> FFN. The encoder layer would be the same without the causal mask.

---
## `TransformerDecoderLayer` constructor (lines 196-250)
| line | attribute | built from | default path |
|---|---|---|---|
| 211-213 | `d_model`, `norm_position`, `use_cross_attention` | args | "pre", False |
| 217 | `self_attention` | `MultiHeadAttention(D, H, dropout)` | mha. gqa branch (221) is `None` |
| 226-230 | `cross_attention` | `None` stubs, only if flag | not created |
| 233 | `ffn` | `create_ffn(ffn_type, D, F, dropout, activation)` | `PositionWiseFeedForward` |
| 238 | `norm1` | `LayerNorm(D)` - before/after self-attention | gamma,beta (D) |
| 240 | `norm2` | cross-attention only (None stub) | absent |
| 241 | `norm3` | `LayerNorm(D)` - before/after FFN | gamma,beta (D) |
| 243-246 | rmsnorm branch | `None` (not implemented) | would crash |
| 250 | `dropout` | `nn.Dropout(p)` on each sub-layer output | |
(The name `norm3` with no `norm2` is why you will see norm1/norm3 in a state_dict.)
Per-layer params (tiny, D=256,F=1024): attention 263,168 + FFN 525,568 + 2 norms 1,024 = 789,760.

## `forward(x, encoder_output=None, self_attn_mask=None, cross_attn_mask=None)` (252-320)
x: (B,T,D). The model calls `layer(x, self_attn_mask=mask)` (`language_model.py:205`).
```python
if self_attn_mask is None:
    self_attn_mask = create_causal_mask(x.size(1), x.device)       # 275 (safety net)
```
### Pre-norm path (config default, lines 277-298)
```python
normed = self.norm1(x)                                                     # 281
attn_output, _ = self.self_attention(normed, normed, normed, self_attn_mask)  # 282
x = x + self.dropout(attn_output)                                          # 283
normed = self.norm3(x)                                                     # 296
ffn_output = self.ffn(normed)                                              # 297
x = x + self.dropout(ffn_output)                                           # 298
```
Math: 
`x1 = x + Drop( MHA( LN1(x) ) )`
`x2 = x1 + Drop( FFN( LN3(x1) ) )`
- The `x + ...` is the **residual**: the sub-layer only learns a correction; the original x flows straight through (gradient highway).
- Q,K,V all come from the same `normed` tensor (self-attention); the causal mask in the call is what makes it decoder-style.
- Norm sits **inside** the branch, so the residual stream itself is never normalized (stable for deep stacks). That is why the model needs one extra `final_norm` after the last layer.

### Post-norm path (lines 300-318)
`x1 = LN1( x + Drop(MHA(x)) )`, `x2 = LN3( x1 + Drop(FFN(x1)) )` (lines 303-305 and 316-318). Original-paper layout; norm sits on the residual stream.

### Tiny shape/number trace, B=1, T=3, D=4 (pre-norm)
```
x      (1,3,4)  --LN1--> normed (1,3,4)
normed --MHA(mask)--> (1,3,4)   [each row = weighted mix of rows <= itself, see attention.md]
x1 = x + that           (1,3,4)
x1 --LN3--> --FFN: 4->F->4--> (1,3,4);  x2 = x1 + that
```
Shape never changes through the layer (B,T,D) -> (B,T,D); that is what allows stacking.

### Cross-attention (286-292, 308-312) - STUB
Intended (encoder-decoder only): `x = x + Drop(MHA(LN2(x), enc, enc, cross_mask))` between self-attention and FFN. Lines are `None`. Skipped anyway because `encoder_output` is None in a decoder-only model.

## `TransformerEncoderLayer` (25-163) - STUB
Same structure without causal mask and with a single FFN; every assignment is `None`. Not used by decoder-only LM.

---
## Who calls it
- Built: `language_model.py:74-89`: list of `num_layers` layers with config values passed one-to-one (`d_model, num_heads, d_ff, dropout, activation, norm_type, norm_position, attention_type, num_kv_heads, ffn_type`).
- Forward: `language_model.py:191-205` loop `for layer in self.layers: x = layer(x, self_attn_mask=mask)`.
- Imports: `transformer.py:20-22` pull `MultiHeadAttention, GroupedQueryAttention, create_causal_mask`, `create_ffn`, `LayerNorm, RMSNorm`.

## Whole inference path through components (B,T token ids -> logits)
```
ids (B,T) -> token_embedding (B,T,D)            language_model.py:159
          -> + sinusoidal PE (positional.md)      :166
          -> causal(*padding) mask (B?,1,T,T)     :171-185
          -> N x TransformerDecoderLayer          :191-205   <- this file
          -> final LayerNorm                      :209
          -> lm_head Linear D->V = logits (B,T,V) :214
```
Generation then takes `logits[:, -1, :]` (last position) to pick the next token (generation thread).

## Where new functionality slots in
- New sub-block (e.g. RAG cross-attention, adapters): insert between line 283 and 296 (after self-attention residual, before FFN); give it its own norm (`norm2` slot already reserved) and residual.
- Cross-attention for encoder-decoder or retrieval memory: fill the stub at 286-292 / 308-312 and pass `encoder_output` from `language_model.py:205`.
- KV cache: needs `self_attention` to accept/return past K,V (attention.md) and this `forward` to pass them through.
- GQA / RMSNorm: fill the `None` branches at 221, 243-246 (then `language_model.py:98-99`).

## PLACEHOLDER - optional features
- [ ] Encoder layer, [ ] cross-attention, [ ] GQA, [ ] RMSNorm branch, [ ] MoE FFN, [ ] KV cache, [ ] RoPE hand-down

## PLACEHOLDER - training-path notes
- Same forward; dropout is active (3 places: attention weights, sub-layer outputs, FFN hidden). Gradient flows through residual adds. To be linked to `training/` and loss (next-token cross entropy on shifted ids) by training thread.
