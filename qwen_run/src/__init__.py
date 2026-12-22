"""
CSC591 Lab 3: Transformer Language Model

This package contains implementations of transformer-based language models
and all necessary components for training and evaluation.
"""

# Import main classes for convenience
from .model import TransformerLanguageModel, ModelConfig  # ┐  → model/: config.py, language_model.py → components/ (attention, feedforward, norm, ...)
from .tokenizer import BPETokenizer, CharacterTokenizer   # │  → tokenizer/: base.py, bpe.py, byte_bpe.py, loading.py
from .training import Trainer                             # ├→ [study] Runs once, top to bottom, when anything is imported from src, so everything is already loaded when the script asks for ModelConfig.  → training/: trainer.py, loss.py, scheduler.py
from .generation import TextGenerator                     # ┘  → generation/: generator.py

__version__ = "0.1.0"

__all__ = [
    "TransformerLanguageModel",
    "ModelConfig",
    "BPETokenizer",
    "CharacterTokenizer",
    "Trainer",
    "TextGenerator",
]
