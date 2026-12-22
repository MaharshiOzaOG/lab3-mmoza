"""Minimal SFT formatting helpers for optional Part 3 discussion."""

from __future__ import annotations

import json  # REASONING

import torch  # REASONING
from torch.utils.data import Dataset  # REASONING


def format_sft_prompt(instruction: str, input_text: str = "") -> str:
    """Format a tiny instruction/input prefix for decoder-only SFT examples."""
    instruction = instruction.strip()
    input_text = input_text.strip()

    if input_text:
        return f"Instruction: {instruction}\nInput: {input_text}\nResponse:"
    return f"Instruction: {instruction}\nResponse:"


# REASONING: (prompt, completion) pairs for SFT on <think> traces. Works with the existing Trainer.
class ReasoningSFTDataset(Dataset):
    """jsonl of {prompt, completion} -> (input_ids, target_ids) pairs.

    Loss masking: the loss already ignores target == pad_token_id (0).
    So every target that is a prompt token is set to 0.
    The model is graded only on what it must write: <think> ... </think> Answer: N <EOS>.
    """

    def __init__(self, jsonl_path, tokenizer, max_len=512, pad_token_id=0):
        self.items = []
        for line in open(jsonl_path, encoding="utf-8"):
            ex = json.loads(line)
            p = [tokenizer.bos_token_id] + tokenizer.encode(ex["prompt"], add_special_tokens=False)
            c = tokenizer.encode(ex["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = (p + c)[: max_len + 1]
            inp = torch.tensor(ids[:-1])            # what the model reads
            tgt = torch.tensor(ids[1:])             # what it must predict (shifted by one)
            tgt[: len(p) - 1] = pad_token_id        # predictions of prompt tokens: no loss
            self.items.append((inp, tgt))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]
