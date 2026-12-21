#!/usr/bin/env python3
"""scripts/train_reasoning_sft.py -- teach the <think> format, starting from your Phase 1 checkpoint.
Reuses the repo's Trainer unchanged; only the dataset is new."""
import argparse, json, sys, torch
sys.path.insert(0, ".")
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer
from src.data.sft_dataset import ReasoningSFTDataset
from src.data.dataloader import create_dataloader
from src.training.trainer import create_trainer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--config", required=True)
ap.add_argument("--tokenizer", required=True); ap.add_argument("--data", default="output/reasoning")
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tok = load_tokenizer(a.tokenizer)
model = TransformerLanguageModel(ModelConfig(**json.load(open(a.config)))).to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model_state_dict"])
train = create_dataloader(ReasoningSFTDataset(f"{a.data}/train.jsonl", tok), batch_size=16)
val = create_dataloader(ReasoningSFTDataset(f"{a.data}/test.jsonl", tok), batch_size=16, shuffle=False)
cfg = {"learning_rate": a.lr, "weight_decay": 0.0, "scheduler_type": "warmup_cosine",
       "warmup_steps": 100, "total_steps": a.epochs * len(train), "checkpoint_dir": "checkpoints/sft_reasoning"}
create_trainer(model, train, val, cfg, dev).train(a.epochs)
