"""REASONING: shared helpers for the SFT, GRPO and eval scripts."""
import json
from collections import Counter

import torch

from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.training.rl.rewards import parse_answer


def load_model(path, device):
    """Checkpoint file -> model on device. The model's shape comes from the checkpoint itself."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"]["model_config"])
    model = TransformerLanguageModel(cfg)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device), ck["config"]["model_config"]


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def prompt_ids(tokenizer, prompt):
    """Prompt text -> token ids. Starts with BOS, like every story the base model was trained on."""
    return [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)


def few_shot_prefix(train, shots):
    """The first `shots` solved training examples, to show the base model the format."""
    return "".join(ex["prompt"] + ex["completion"] + "\n\n" for ex in train[:shots])


@torch.no_grad()
def evaluate(model, tokenizer, data, n=500, prefix="", max_new_tokens=96):
    """Greedy answer to each question. Returns (accuracy, format rate)."""
    device = next(model.parameters()).device
    model.eval()
    right = 0
    formatted = 0
    data = data[:n]
    for i, ex in enumerate(data):
        if i % 100 == 0:
            print(f"  eval {i}/{len(data)}", flush=True)
        p = prompt_ids(tokenizer, prefix + ex["prompt"])
        out = model.generate(torch.tensor([p], device=device), max_new_tokens, do_sample=False)
        text = tokenizer.decode(out[0, len(p):].tolist())
        answer = parse_answer(text)
        formatted += answer is not None
        right += answer == ex["answer"]
    return right / len(data), formatted / len(data)


def trivial_baseline(train, test):
    """Always say the most common training answer. Returns (that answer, accuracy on test)."""
    guess = Counter(ex["answer"] for ex in train).most_common(1)[0][0]
    return guess, sum(ex["answer"] == guess for ex in test) / len(test)


def group_by_length(tokenizer, data, prefix=""):
    """REASONING v2: {prompt length: [examples]}. Prompts of the same length can share one batch
    without any padding, so one generate() call answers many questions at once."""
    groups = {}
    for ex in data:
        n = len(prompt_ids(tokenizer, prefix + ex["prompt"]))
        groups.setdefault(n, []).append(ex)
    return groups


@torch.no_grad()
def evaluate_batched(model, tokenizer, data, batch=64, max_new_tokens=96):
    """REASONING v2: same as evaluate() (greedy answers), but many same-length questions per call.
    Returns (accuracy, format rate)."""
    device = next(model.parameters()).device
    model.eval()
    right = 0
    formatted = 0
    for group in group_by_length(tokenizer, data).values():
        for b in range(0, len(group), batch):
            chunk = group[b:b + batch]
            ids = torch.tensor([prompt_ids(tokenizer, ex["prompt"]) for ex in chunk], device=device)
            out = model.generate(ids, max_new_tokens, do_sample=False)
            for ex, row in zip(chunk, out[:, ids.size(1):].tolist()):
                if tokenizer.eos_token_id in row:
                    row = row[: row.index(tokenizer.eos_token_id)]       # cut at the first EOS
                answer = parse_answer(tokenizer.decode(row))
                formatted += answer is not None
                right += answer == ex["answer"]
    return right / len(data), formatted / len(data)
