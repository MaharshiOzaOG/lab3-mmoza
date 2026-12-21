"""Load a model checkpoint (base model or RAG-SFT model: both are saved the same way)."""

import torch

from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel


def load_model(checkpoint_path: str, device):
    """checkpoint file -> (model on device, the checkpoint dict)."""
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"]["model_config"])
    model = TransformerLanguageModel(cfg)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device), ck
