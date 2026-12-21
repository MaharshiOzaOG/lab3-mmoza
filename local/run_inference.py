#!/usr/bin/env python3
"""LOCAL ONLY wrapper around submission/standalone_inference.py.

The committed submission/model_config.json (384d, 6 layers, pre-norm) does not
match submission/best_model.pt (256d, 4 layers, 4 heads, post-norm), so the
original script fails with size-mismatch errors. This wrapper leaves every
committed file untouched and only swaps in a config that matches the checkpoint.

Usage (same flags as standalone_inference.py, plus an optional --config):
    python local/run_inference.py --prompt "Once upon a time" --device cuda
    python local/run_inference.py --config local/model_config_from_ckpt.json --prompt "..."
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = ROOT / "submission"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "model_config_from_ckpt.json"

# Pull out our extra --config flag; everything else goes to the original script.
config_path = DEFAULT_CONFIG
argv = sys.argv[1:]
if "--config" in argv:
    i = argv.index("--config")
    config_path = Path(argv[i + 1]).resolve()
    del argv[i : i + 2]
sys.argv = [str(SUBMISSION / "standalone_inference.py"), *argv]

spec = importlib.util.spec_from_file_location("standalone_inference", SUBMISSION / "standalone_inference.py")
si = importlib.util.module_from_spec(spec)
spec.loader.exec_module(si)

_original_load = si.ModelConfig.load


def _load_matching_config(_ignored_path):
    print(f"[local wrapper] using model config: {config_path}", file=sys.stderr)
    return _original_load(str(config_path))


si.ModelConfig.load = staticmethod(_load_matching_config)

if __name__ == "__main__":
    code = si.main()
    if torch.cuda.is_available():
        print(f"[local wrapper] peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB", file=sys.stderr)
    raise SystemExit(code)
