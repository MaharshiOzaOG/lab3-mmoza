#!/usr/bin/env python3
"""LOCAL ONLY: run scripts/train_model.py unchanged, then report GPU memory and time."""
import runpy, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Optional: --fixed_init patches the unfinished _init_weights TODO at runtime
# (std=0.02 normal for Linear/Embedding, zero bias). No repo file is changed.
if "--fixed_init" in sys.argv:
    sys.argv.remove("--fixed_init")
    import torch.nn as nn
    from src.model.language_model import TransformerLanguageModel

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    TransformerLanguageModel._init_weights = _init_weights
    print("[local wrapper] using std=0.02 weight init (runtime patch)")
sys.argv = [str(ROOT / "scripts" / "train_model.py"), *sys.argv[1:]]
t0 = time.perf_counter()
runpy.run_path(sys.argv[0], run_name="__main__")
dt = time.perf_counter() - t0
if torch.cuda.is_available():
    print(f"[local wrapper] peak GPU memory allocated: {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    print(f"[local wrapper] peak GPU memory reserved:  {torch.cuda.max_memory_reserved()/2**20:.0f} MiB")
print(f"[local wrapper] total wall time: {dt:.1f} s")
