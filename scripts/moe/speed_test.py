"""
MOE STEP 1: 5-minute GPU speed test. Trains nothing that is kept: random start, real text, results thrown away.

For each setup it runs training steps (forward + backward + AdamW, mixed precision, batch 8)
for SECONDS seconds and measures tokens per second and peak GPU memory:
    dense       configs/base_quick.yaml  (today's model)
    moe_b       configs/moe_b.yaml       (1 shared + 8 routed, top-2, SwiGLU experts)
    moe_b_log   moe_b with the routing recorder on every step (worst case for the logs)
at 2 lengths: 256 tokens (stories) and 512 tokens (longest task prompts).

Usage (from the backup folder, GPU free):
    .venv\\Scripts\\python.exe scripts\\moe\\speed_test.py
Writes: runs\\moe_step1\\speed_test.csv and prints a table.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.analysis.routing import TASKS, RoutingRecorder
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer

SECONDS = 40          # per setup and length: 3 setups x 2 lengths x (40 s + warm-up) = about 5 min
BATCH = 8
OUT = Path("runs/moe_step1/speed_test.csv")

device = torch.device("cuda")
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
tokens = np.memmap("output/packed/tinystories_300k/tokens.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)


def batch_of(length):
    """BATCH random windows of real story text, each `length + 1` tokens (input and shifted target)."""
    starts = rng.integers(0, len(tokens) - length - 2, BATCH)
    block = torch.tensor(np.stack([tokens[s: s + length + 1] for s in starts]).astype(np.int64), device=device)
    return block[:, :-1], block[:, 1:]


def build(path):
    m = yaml.safe_load(open(path))["model"]
    cfg = ModelConfig(vocab_size=tok.vocab_size, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                      eos_token_id=tok.eos_token_id, **m)
    return TransformerLanguageModel(cfg).to(device)


def run(name, path, length, log_routing):
    torch.manual_seed(0)
    model = build(path)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    recorder = RoutingRecorder(model) if log_routing else None
    if recorder:
        recorder.on()
    torch.cuda.reset_peak_memory_stats()

    def step():
        x, y = batch_of(length)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss = loss + 0.01 * sum(getattr(layer.ffn, "aux_loss", 0.0) for layer in model.layers)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if recorder:
            zeros = torch.zeros_like(x)
            recorder.collect(torch.full_like(x, TASKS.index("story")), zeros, zeros, torch.ones_like(x))
        return loss.item()

    for _ in range(5):          # warm-up, not timed
        step()
    torch.cuda.synchronize()
    start, steps, loss = time.time(), 0, 0.0
    while time.time() - start < SECONDS:
        loss = step()
        steps += 1
    torch.cuda.synchronize()
    took = time.time() - start
    result = {"setup": name, "length": length, "steps": steps,
              "tokens_per_s": round(steps * BATCH * length / took),
              "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20),
              "last_loss": round(loss, 3)}
    del model, opt
    torch.cuda.empty_cache()
    return result


def main():
    if OUT.exists():
        sys.exit(f"{OUT} already exists: rename it first so the old result is kept.")
    print(f"GPU: {torch.cuda.get_device_name(0)}   {SECONDS} s per setup, batch {BATCH}")
    results = []
    for length in (256, 512):
        for name, path, log in [("dense", "configs/base_quick.yaml", False),
                                ("moe_b", "configs/moe_b.yaml", False),
                                ("moe_b_log", "configs/moe_b.yaml", True)]:
            r = run(name, path, length, log)
            results.append(r)
            print(f"  {name:10s} len {length}: {r['tokens_per_s']:>7,} tokens/s   peak {r['peak_mem_mb']:>5,} MB   "
                  f"({r['steps']} steps, loss {r['last_loss']})")
    print()
    for length in (256, 512):
        by = {r["setup"]: r for r in results if r["length"] == length}
        print(f"len {length}: MoE is {by['dense']['tokens_per_s'] / by['moe_b']['tokens_per_s']:.2f}x slower than dense; "
              f"logging costs {100 * (1 - by['moe_b_log']['tokens_per_s'] / by['moe_b']['tokens_per_s']):.0f}% more")
    dense_rate = next(r for r in results if r["setup"] == "dense" and r["length"] == 256)["tokens_per_s"]
    moe_rate = next(r for r in results if r["setup"] == "moe_b_log" and r["length"] == 256)["tokens_per_s"]
    print(f"\nStage 1 (60M tokens) guess: dense {60e6 / dense_rate / 3600:.1f} h, MoE with logs {60e6 / moe_rate / 3600:.1f} h "
          f"(raw step speed only; the real run adds evaluation and saving).")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
