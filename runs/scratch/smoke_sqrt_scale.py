"""Scratch A/B: same smoke run, but token embeddings multiplied by sqrt(d_model) before the sinusoidal PE."""
import math, runpy, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model.language_model import TransformerLanguageModel
orig = TransformerLanguageModel.forward
def patched_forward(self, input_ids, *a, **k):
    emb = self.token_embedding
    real = emb.forward
    emb.forward = lambda ids: real(ids) * math.sqrt(self.config.d_model)
    try:
        return orig(self, input_ids, *a, **k)
    finally:
        emb.forward = real
TransformerLanguageModel.forward = patched_forward
sys.argv = [str(ROOT / "scripts/train_model.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
