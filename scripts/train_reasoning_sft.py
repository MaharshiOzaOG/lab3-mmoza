#!/usr/bin/env python3
r"""REASONING step 2: SFT. Teach the base model the <think> ... </think> Answer: N format.

Reuses the repo's Trainer unchanged. Only the dataset is new (ReasoningSFTDataset).

usage:
  .venv\Scripts\python.exe scripts\train_reasoning_sft.py --ckpt checkpoints\base_quick\best_model.pt --out checkpoints\reasoning_sft
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
from src.data.dataloader import create_dataloader
from src.data.sft_dataset import ReasoningSFTDataset
from src.tokenizer.loading import load_tokenizer
from src.training.rl.utils import evaluate, load_jsonl, load_model
from src.training.trainer import create_trainer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="base model checkpoint")
ap.add_argument("--out", default="checkpoints/reasoning_sft")
ap.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = load_tokenizer(a.tokenizer)
model, model_config = load_model(a.ckpt, dev)
train = create_dataloader(ReasoningSFTDataset(f"{a.data}/train.jsonl", tok), batch_size=a.batch)
val = create_dataloader(ReasoningSFTDataset(f"{a.data}/test.jsonl", tok), batch_size=a.batch, shuffle=False)

cfg = {
    "learning_rate": a.lr,
    "weight_decay": 0.0,
    "scheduler_type": "warmup_cosine",
    "warmup_steps": 100,
    "total_steps": a.epochs * len(train),
    "max_grad_norm": 1.0,
    "use_amp": True,
    "pad_token_id": 0,
    "checkpoint_dir": a.out,
    "model_config": model_config,   # saved inside the checkpoint, so load_model() can rebuild it
}
create_trainer(model, train, val, cfg, dev).train(a.epochs)

# best_model.pt = lowest validation loss. Measure it on the held-out questions.
model, _ = load_model(f"{a.out}/best_model.pt", dev)
acc, fmt = evaluate(model, tok, load_jsonl(f"{a.data}/test.jsonl"))
print(f"after SFT: accuracy {acc:.3f}  format {fmt:.3f}")
