# `src/components/__init__.py` (59 lines)

## What it does
Pure re-export. No math, no classes defined here. It runs `from .attention import ...`, `from .feedforward import ...` etc. (lines 8-31) so that other code can write
`from ..components import TransformerDecoderLayer` instead of `from ..components.transformer import TransformerDecoderLayer`.
`__all__` (lines 33-59) lists the public names; it only matters for `from components import *`.

Importing the package executes all 6 modules once (activation, attention, feedforward, normalization, positional, transformer). Import order matters only for `feedforward` -> `activation` and `transformer` -> `attention/feedforward/normalization` (relative imports inside the files).

## Exports -> file -> used by the inference path?
| Name | Defined in | Used in inference model? |
|---|---|---|
| `SinusoidalPositionalEncoding` | positional.py | YES `language_model.py:63` |
| `TransformerDecoderLayer` | transformer.py | YES `language_model.py:76` (x num_layers) |
| `create_causal_mask`, `create_padding_mask` | attention.py | YES `language_model.py:171, 178` |
| `LayerNorm` | normalization.py | YES `language_model.py:96` (final norm), inside every decoder layer |
| `RMSNorm` | normalization.py | only if `norm_type="rmsnorm"` (`language_model.py:98`) - see caveats |
| `MultiHeadAttention`, `ScaledDotProductAttention` | attention.py | YES, via the decoder layer |
| `create_ffn`, `PositionWiseFeedForward`, `get_activation`, `GELU`, `ReLU`, `SiLU`, `GLU` | feedforward/activation | YES, via the decoder layer |
| `GroupedQueryAttention`, `GLUFeedForward`, `MixtureOfExperts`, `RotaryPositionalEmbedding`, `LearnedPositionalEmbedding`, `TransformerEncoderLayer`, `PreNorm`, `PostNorm` | various | NOT used (stubs / optional) |

## Who imports this package
- `src/model/language_model.py:23-29` (`from ..components import (...)`), plus lazy `from ..components import LayerNorm` (line 95) and `RMSNorm` (line 98).
- `tests/test_attention.py:10` imports `src.components.attention` directly (bypasses `__init__`).
- `submission/standalone_inference.py` does NOT import components; it imports `src.model.language_model` (line 18), which pulls components in.

## Where new functionality slots in
Add the class in its own file (or an existing one), then add **one import line** here and **one string in `__all__`**. Nothing else in this file changes.

## PLACEHOLDER - optional features
- [ ] RoPE export is present but class is a stub (positional.py). 
- [ ] New attention / FFN / norm variants: add here once implemented.

## PLACEHOLDER - training-path notes
- Training uses the same `TransformerLanguageModel`, so components are imported identically. Differences (dropout active, `model.train()`, no KV cache) to be filled in by the training thread.
