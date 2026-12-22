#!/usr/bin/env python3
"""RAG fine-tuning (SFT): teach a pre-trained model to answer a question from the passages in its prompt.

One training example:
    input  =  [BOS] "Context: <top-3 BM25 passages> Question: <q> Answer:"  " <answer>" [EOS]
    loss   =  only on the answer tokens (and EOS). The prompt tokens get label -100 = ignored.
If BM25 misses the right card, it replaces the 3rd passage (so the model never learns to make answers up).

Usage (checkpoint path is an argument, so it can be re-run on the final base model):
    .venv\\Scripts\\python.exe scripts\\train_rag_sft.py --base_checkpoint checkpoints\\base_quick\\best_model.pt --out checkpoints\\rag_sft_quick
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import BM25, build_rag_prompt, chunk_text  # noqa: E402
from src.rag.load import load_model  # noqa: E402
from src.tokenizer.loading import load_tokenizer  # noqa: E402


def make_example(row, bm, tok, max_seq_len, max_new_tokens, k=3):
    """One jsonl row -> (input_ids, labels), both plain lists of ints."""
    top = [i for i, _ in bm.top_k(row["question"], k)]
    if row["chunk"] not in top:
        top[-1] = row["chunk"]                                  # make sure the right card is there
    passages = [bm.chunks[i] for i in top]
    prompt = build_rag_prompt(row["question"], passages, tok, max_seq_len, max_new_tokens)

    prompt_ids = [tok.bos_token_id] + tok.encode(prompt, add_special_tokens=False)
    answer_ids = tok.encode(" " + row["answer"], add_special_tokens=False) + [tok.eos_token_id]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids             # learn only the answer
    return input_ids, labels


def make_batch(examples, pad_id, device):
    """Pad to the longest example in the batch. Padding goes on the right, so (with the causal mask)
    no real token ever looks at a pad token; pad labels are -100 so they add no loss."""
    longest = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), longest), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), longest), -100, dtype=torch.long)
    for row, (ids, lab) in enumerate(examples):
        input_ids[row, :len(ids)] = torch.tensor(ids)
        labels[row, :len(lab)] = torch.tensor(lab)
    return input_ids.to(device), labels.to(device)


def answer_loss(model, input_ids, labels):
    """Next-token loss: logits at position t predict the token at t+1."""
    logits, _ = model(input_ids)                               # (B, T, vocab)
    logits = logits[:, :-1, :]                                 # (B, T-1, vocab)  predictions for t+1
    targets = labels[:, 1:]                                    # (B, T-1)         the real next tokens
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100)


def main():
    parser = argparse.ArgumentParser(description="RAG SFT")
    parser.add_argument("--base_checkpoint", required=True)
    parser.add_argument("--out", default="checkpoints/rag_sft_quick")
    parser.add_argument("--data", default="output/rag")
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_new_tokens", type=int, default=16, help="room kept for the answer")
    parser.add_argument("--max_steps", type=int, default=0, help="stop early (0 = no limit), for quick tests")
    parser.add_argument("--val_size", type=int, default=300, help="train questions held out to watch the loss")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    if any(out.glob("*.pt")) or (out / "train_log.csv").exists():    # KEEP OLD RUNS: never overwrite an earlier run
        sys.exit(f"{out} already holds a run. Use a new --out folder (old runs are never overwritten).")
    out.mkdir(parents=True, exist_ok=True)

    # 1) model + tokenizer + retriever
    model, base_ck = load_model(args.base_checkpoint, device)
    max_seq_len = model.config.max_seq_len
    tok = load_tokenizer(args.tokenizer)
    chunks = chunk_text(Path(args.data, "corpus.txt").read_text(encoding="utf-8"), max_words=80)
    bm = BM25(chunks)

    # 2) all training examples, built once
    rows = [json.loads(line) for line in open(Path(args.data, "train.jsonl"), encoding="utf-8")]
    examples = [make_example(r, bm, tok, max_seq_len, args.max_new_tokens) for r in rows]
    val, train = examples[:args.val_size], examples[args.val_size:]
    print(f"device {device} | train {len(train)}  val {len(val)} | longest {max(len(e[0]) for e in examples)} tokens")

    # 3) optimizer: AdamW, 50 warmup steps, then cosine down to 10% of lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    def lr_at(step):
        if step < 50:
            return args.lr * (step + 1) / 50
        progress = (step - 50) / max(1, total_steps - 50)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def val_loss():
        model.eval()
        total = 0.0
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for s in range(0, len(val), args.batch_size):
                ids, lab = make_batch(val[s:s + args.batch_size], tok.pad_token_id, device)
                total += answer_loss(model, ids, lab).item()
        model.train()
        return total / math.ceil(len(val) / args.batch_size)

    # 4) training loop
    log = open(out / "train_log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "val_loss", "lr"])
    print(f"step 0  val_loss {val_loss():.4f}  (before SFT)")
    model.train()
    step, start = 0, time.time()
    for epoch in range(args.epochs):
        rng.shuffle(train)
        for s in range(0, len(train), args.batch_size):
            if args.max_steps and step >= args.max_steps:
                break
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            ids, lab = make_batch(train[s:s + args.batch_size], tok.pad_token_id, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = answer_loss(model, ids, lab)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % 50 == 0 or step == total_steps:
                v = val_loss() if step % 200 == 0 or step == total_steps else ""
                writer.writerow([step, round(loss.item(), 4), v and round(v, 4), lr_at(step)])
                log.flush()
                print(f"epoch {epoch + 1}  step {step}/{total_steps}  loss {loss.item():.4f}"
                      + (f"  val_loss {v:.4f}" if v != "" else "") + f"  {time.time() - start:.0f}s")
    log.close()

    # 5) save in the same format as the base checkpoints, so every script can load it
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"model_config": base_ck["config"]["model_config"], "rag_sft": vars(args)},
        "global_step": step,
    }, out / "best_model.pt")
    print(f"saved {out / 'best_model.pt'}  ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
