# `src/components/feedforward.py` (381 lines)

Implemented: `PositionWiseFeedForward`, `create_ffn` ("standard" branch only).
**Stubs**: `GLUFeedForward`, `MixtureOfExperts` (+ `load_balancing_loss`), and the `glu/swiglu/geglu/moe` branches of `create_ffn` (they `return None`).
`test_ffn` (346-381) is a demo; it would crash on the stubs.

Role: attention moves information **between** tokens; the FFN transforms each token **on its own** ("position-wise": same two matrices applied to every position).

---
## `PositionWiseFeedForward(d_model, d_ff, dropout=0.1, activation="relu")` (lines 25-84)
### Constructor (45-65)
| line | attribute | what | shape |
|---|---|---|---|
| 56 | `linear1 = nn.Linear(D, F)` | expand | W1 (F, D), b1 (F) |
| 59 | `linear2 = nn.Linear(F, D)` | project back | W2 (D, F), b2 (D) |
| 63 | `activation = get_activation(name)` | non-linearity (see activation.md) | none |
| 65 | `dropout = nn.Dropout(p)` | applied to the hidden layer | none |
Params: D*F + F + F*D + D. Tiny config D=256, F=1024: 525,568 per layer (about 2/3 of a layer's weights; attention is 263,168).
`nn.Linear(in,out)` stores W as (out,in) and computes `x W^T + b`.

### `forward(x)` x: (B,T,D) (67-84)
```python
x = self.linear1(x)       # 79   (B,T,D) -> (B,T,F)    h = x W1^T + b1
x = self.activation(x)    # 80   a = act(h)
x = self.dropout(x)       # 81   randomly zero some of a (training only)
x = self.linear2(x)       # 82   (B,T,F) -> (B,T,D)    y = a W2^T + b2
```
Equation: `FFN(x) = W2 * dropout( act(W1 x + b1) ) + b2` for each token vector x.

Worked example, D=2, F=3, token x=[1,-1], biases 0, act=ReLU:
```
W1 = [[1 0],[0 1],[1 1]]   h = W1 x = [1, -1, 0]
ReLU -> [1, 0, 0]
W2 = [[1 1 0],[0 1 1]]     y = W2 a = [1, 0]
```
Neuron 1 (second hidden unit) was negative so it was switched off: the non-linearity decides which hidden features contribute. Every token in the (B,T) grid goes through the same W1,W2 independently - reshape (B,T,D) to (B*T,D) and nothing changes.

## `create_ffn(ffn_type, d_model, d_ff, dropout, activation, **kwargs)` (305-343)
String -> module factory. `"standard"` returns `PositionWiseFeedForward(d_model, d_ff, dropout, activation)` (line 330). Other strings return `None` (332-340) so a model built with `ffn_type="swiglu"` would fail at the first forward; unknown strings raise `ValueError` (342).

## `GLUFeedForward` (87-163) - STUB
Planned math (from the docstring, swiglu with `activation="silu"`): `linear1: D -> 2F`, split in half `x1, x2`, `h = x1 * act(x2)`, dropout, `linear2: F -> D`. SwiGLU is used in LLaMA-style models. Note it needs `linear1` to be **2F wide** because half is consumed by the gate.

## `MixtureOfExperts` (166-302) - STUB
Planned math: router `gate: D -> E`; `p = softmax(gate(x))`; keep top-k experts per token, renormalize; `y = sum_k p_k * Expert_k(x)`; plus a load-balancing loss so all experts get used.

---
## Who calls it
- `create_ffn` is called from `transformer.py:233` (decoder layer, with `ffn_type=config.ffn_type`) and imported at `transformer.py:21`.
- `ffn_type` flows `config.ffn_type -> language_model.py:85 -> TransformerDecoderLayer`.
- FFN forward is called at `transformer.py:297` (pre-norm) / `:316` (post-norm).

## Where new functionality slots in
Write the class here, then (1) export in `__init__.py`, (2) replace the `return None` for its name in `create_ffn` (329-340). The decoder layer needs no change because it only calls `self.ffn(x)`.
MoE caveat: its auxiliary loss must be collected by the training loop (new return value or attribute), which does not exist yet.

## PLACEHOLDER - optional features
- [ ] GLU / SwiGLU / GeGLU, [ ] MoE + load-balancing loss

## PLACEHOLDER - training-path notes
- Dropout on hidden activations is active in training. MoE aux loss would be added to the LM loss in `training/`.
