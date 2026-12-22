#!/usr/bin/env python3
"""LOCAL ONLY: generate samples from local smoke checkpoints and the submission checkpoint."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = load_tokenizer(str(ROOT / "assets/tokenizers/english_bytebpe_8k.json"))
models = {
    "smoke run 1 (init as committed)": ROOT / "checkpoints/local_smoke_amp/best_model.pt",
    "smoke run 2 (std 0.02 init patch)": ROOT / "checkpoints/local_smoke_amp_init/best_model.pt",
    "submission best_model.pt (for reference)": ROOT / "submission/best_model.pt",
}
prompts = ["Once upon a time", "The little dog was", "Lily wanted to"]
out = {}
for name, path in models.items():
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"]["model_config"])
    m = TransformerLanguageModel(cfg); m.load_state_dict(ck["model_state_dict"]); m.to(dev).eval()
    out[name] = {"epoch": ck.get("epoch"), "global_step": ck.get("global_step"),
                 "best_val_loss": ck.get("best_val_loss"), "norm_position": cfg.norm_position, "samples": {}}
    for p in prompts:
        torch.manual_seed(42)
        ids = torch.tensor([tok.encode(p, add_special_tokens=False)], device=dev)
        with torch.no_grad():
            g = m.generate(input_ids=ids, max_new_tokens=50, temperature=0.8, top_k=50, do_sample=True)
        out[name]["samples"][p] = tok.decode(g[0].tolist(), skip_special_tokens=True)
json.dump(out, open(ROOT / "local/samples.json", "w"), indent=2)
print(json.dumps(out, indent=2))
