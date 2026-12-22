#!/usr/bin/env python3
"""
FINAL TEST: how well does a trained base model write stories?

It checks three simple things and saves them to a JSON file:
1. Samples: the model continues a few prompts (sampling and greedy).
2. Repetition: how many word pairs in the samples are unique (distinct-2). Near 1.0 = little repeating.
3. Speed: tokens per second with the KV cache on and off (same output, cache should be faster).

Usage:
    python scripts/test_generation.py --checkpoint checkpoints/base_quick/best_model.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer

PROMPTS = [
    "Once upon a time",
    "The little dog was",
    "Lily wanted to",
    "One day, Tom and his mom went to the park.",
    "The sun was hot, so",
]


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ModelConfig.from_dict(checkpoint["config"]["model_config"])
    model = TransformerLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, config, checkpoint


def continue_prompt(model, tokenizer, prompt, device, do_sample, max_new_tokens=100, use_cache=True):
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    ids = torch.tensor([[tokenizer.bos_token_id] + ids], device=device)
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=50,
            top_p=0.95,
            do_sample=do_sample,
            use_cache=use_cache,
        )
    return tokenizer.decode(out[0].tolist(), skip_special_tokens=True)


def distinct_2(texts):
    """Unique word pairs / all word pairs, over all texts."""
    pairs = []
    for text in texts:
        words = text.split()
        pairs += list(zip(words, words[1:]))
    if not pairs:
        return 0.0
    return len(set(pairs)) / len(pairs)


def tokens_per_second(model, tokenizer, device, use_cache, new_tokens=200):
    ids = torch.tensor([[tokenizer.bos_token_id] + tokenizer.encode("Once upon a time", add_special_tokens=False)], device=device)
    torch.manual_seed(0)
    with torch.no_grad():
        model.generate(input_ids=ids, max_new_tokens=10, do_sample=False, use_cache=use_cache)  # warm up the GPU
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.generate(input_ids=ids, max_new_tokens=new_tokens, do_sample=False, use_cache=use_cache)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    made = out.shape[1] - ids.shape[1]
    return made / seconds, out[0].tolist()


def main():
    parser = argparse.ArgumentParser(description="Test story generation of a base model")
    parser.add_argument("--checkpoint", default="checkpoints/base_quick/best_model.pt")
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--out", default="runs/final_tests/generation.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(args.tokenizer)
    model, config, checkpoint = load_model(args.checkpoint, device)
    num_params = sum(p.numel() for p in model.parameters())  # tied embedding is counted once

    print(f"Model: {args.checkpoint}")
    print(f"Parameters: {num_params:,}   best val loss: {checkpoint['best_val_loss']:.4f}")

    # 1. Samples
    samples = []
    for i, prompt in enumerate(PROMPTS):
        torch.manual_seed(i)
        sampled = continue_prompt(model, tokenizer, prompt, device, do_sample=True)
        greedy = continue_prompt(model, tokenizer, prompt, device, do_sample=False)
        samples.append({"prompt": prompt, "sampled": sampled, "greedy": greedy})
        print(f"\nPROMPT: {prompt}\n  sampled: {sampled}\n  greedy:  {greedy}")

    # 2. Repetition
    sampled_d2 = distinct_2([s["sampled"] for s in samples])
    greedy_d2 = distinct_2([s["greedy"] for s in samples])
    print(f"\ndistinct-2  sampled {sampled_d2:.3f}   greedy {greedy_d2:.3f}")

    # 3. Speed, KV cache on vs off (greedy, so both must give the same tokens)
    speed_cache, tokens_cache = tokens_per_second(model, tokenizer, device, use_cache=True)
    speed_no_cache, tokens_no_cache = tokens_per_second(model, tokenizer, device, use_cache=False)
    same_output = tokens_cache == tokens_no_cache
    print(f"tokens/s  with KV cache {speed_cache:.1f}   without {speed_no_cache:.1f}   same output: {same_output}")

    result = {
        "checkpoint": args.checkpoint,
        "parameters": num_params,
        "model_config": config.to_dict(),
        "best_val_loss": checkpoint["best_val_loss"],
        "global_step": checkpoint.get("global_step"),
        "samples": samples,
        "distinct_2": {"sampled": sampled_d2, "greedy": greedy_d2},
        "tokens_per_second": {"kv_cache": speed_cache, "no_cache": speed_no_cache, "same_output": same_output},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
