# `src/components/activation.py` (364 lines)

Element-wise non-linearities. No weights anywhere. Without one between the two FFN linears, `W2(W1 x) = (W2 W1) x` collapses into a single linear map.
Helpers `visualize_activations`, `compare_activation_properties`, `test_activations` (205-364) are demos, not used by the model.

All classes are `nn.Module` with no `__init__` (except GELU) - they hold no parameters; `forward` is one line.

| class | code | equation | x = -2, -1, 0, 1, 2 |
|---|---|---|---|
| `ReLU` (20-48) | `F.relu(x)` line 48 | max(0,x) | 0, 0, 0, 1, 2 |
| `GELU(approximate="tanh")` (51-93) | `F.gelu(x, approximate=self.approximate)` line 93 (`__init__` stores the string at 76) | 0.5 x (1 + tanh( sqrt(2/pi) (x + 0.044715 x^3) )) ~ x * Phi(x) | -0.045, -0.159, 0, 0.841, 1.955 |
| `SiLU` (96-128) | `F.silu(x)` line 128 | x * sigmoid(x) = x/(1+e^-x) | -0.238, -0.269, 0, 0.731, 1.762 |
| `GLU` (131-169) | `a, b = torch.chunk(x, 2, dim=-1)` (165); `a * torch.sigmoid(b)` (169) | a * sigma(b) | see below |

Reading the code for GELU: x is multiplied by a smooth gate between 0 and 1 (the tanh term). ReLU's gate is a hard 0/1 step; GELU/SiLU's gate is smooth, so small negative inputs leak through a little.

### GLU
`chunk(x, 2, dim=-1)` splits the last axis in half: (..., 2m) -> two tensors (..., m). Output = elementwise `a * sigmoid(b)`: `b` decides, per feature, how much of `a` passes (0..1).
Example x = [2, -1 | 0, 3] -> a=[2,-1], b=[0,3] -> sigma(b)=[0.5, 0.953] -> out [1.0, -0.953]. Output width is **half** the input width - so a layer using it needs a first Linear of width 2*F (see feedforward.md, GLUFeedForward stub).

### `get_activation(name)` (173-201)
Builds a dict of instances (188-194) keyed `relu, gelu, silu, swish (=silu), glu`, returns `activations[name.lower()]` or raises `ValueError`. Note it instantiates all five every call (cheap, no weights).

## Who calls it
- `feedforward.py:22` imports it; `feedforward.py:63` `self.activation = get_activation(activation)` in `PositionWiseFeedForward`; used at `feedforward.py:80`.
- Name comes from `config.activation` -> `language_model.py:81` -> `TransformerDecoderLayer(activation=...)` -> `create_ffn(...)`. The tiny config uses `"gelu"`.
- Exported in `__init__.py` but nothing outside `components/` imports the classes directly.

## Where new functionality slots in
New activation: write class here (forward only), add a key in the dict at line 188-194. Nothing else changes, because everything goes through the name string.

## PLACEHOLDER - optional features
- [ ] GELU "none" (exact erf) is available via `approximate="none"` but the dict builds only the tanh version.
- [ ] SwiGLU / GeGLU gating wiring lives in `GLUFeedForward` (stub).

## PLACEHOLDER - training-path notes
- Backward uses the derivatives automatically (ReLU: 0/1; GELU/SiLU smooth). Nothing here is different between train and eval.
