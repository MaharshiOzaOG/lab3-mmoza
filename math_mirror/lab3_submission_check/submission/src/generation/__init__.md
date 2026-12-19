# `src/generation/__init__.py` (12 lines)

## Math content
None. It is pure wiring.

## What the code does
```
7:  from .generator import TextGenerator, BeamSearchGenerator
9:  __all__ = ["TextGenerator", "BeamSearchGenerator"]
```
- Line 7 runs `generator.py` once, when anything imports `src.generation`, and binds two class names into the package namespace. The leading `.` means "the module `generator` next to me".
- `__all__` only controls what `from src.generation import *` exposes. Explicit imports work without it.
- Note that `compare_sampling_strategies` and `test_generator` are NOT exported. Reach them via `src.generation.generator`, as `scripts/generate_text.py` does.

## Import chain (who gets `TextGenerator`)
```
src/__init__.py:12        from .generation import TextGenerator      -> `from src import TextGenerator` works
scripts/generate_text.py  from src.generation.generator import BeamSearchGenerator, TextGenerator, compare_sampling_strategies
standalone_inference.py   does NOT import src.generation at all
```
Importing anything under `src` first runs `src/__init__.py`. That imports model, tokenizer, training (which imports torch, etc.) and generation, so one broken file breaks every import.

## PLACEHOLDER: new exports
When you add a class (e.g. `RAGGenerator`), add it in two places: the import on line 7 and `__all__`. If you also want `from src import RAGGenerator`, add it to `src/__init__.py` too.
