"""Tokenizer loading helpers used by scripts and tests."""

from __future__ import annotations

import json

from .base import CharacterTokenizer
from .bpe import BPETokenizer
from .byte_bpe import ByteLevelBPETokenizer


def detect_tokenizer_type(tokenizer_path: str) -> str:  # [study] opens tokenizer.json into a dict (data), then checks its keys
    """Detect which tokenizer implementation should load a JSON file."""
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "char_to_id" in data:  # [study] "char_to_id" is not in our tokenizer.json, so this is skipped
        return "char"  # [study] character tokenizer
    if (
        data.get("model", {}).get("type") == "BPE"  # [study] "model" block in tokenizer.json (line 57): "type" is "BPE"
        and data.get("pre_tokenizer", {}).get("type") == "ByteLevel"  # [study] "pre_tokenizer" block (line 44): "type" is "ByteLevel" → byte-level BPE
    ):
        return "byte_bpe"  # [study] BPE model + ByteLevel pre-tokenizer → byte-level BPE tokenizer
    if "token_to_id" in data or "merges" in data:
        return "bpe"
    raise ValueError(f"Unknown tokenizer format in {tokenizer_path}")


def load_tokenizer(tokenizer_path: str):
    """Load a tokenizer file produced by the lab scripts."""
    tokenizer_type = detect_tokenizer_type(tokenizer_path)

    if tokenizer_type == "char":
        tokenizer = CharacterTokenizer()
    elif tokenizer_type == "byte_bpe":
        tokenizer = ByteLevelBPETokenizer()  # [study] makes our tokenizer object (runs __init__)
    else:
        tokenizer = BPETokenizer()

    tokenizer.load(tokenizer_path)  # [study] runs load() on this same tokenizer object; inside load, self = this tokenizer
    return tokenizer  # [study] ready tokenizer goes back to load_runtime
