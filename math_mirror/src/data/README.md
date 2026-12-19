# Math mirror: `src/data/`

Scope: only the **data** folder. Source in `src/data/` is untouched. Line numbers below are for the files as they are on `main`.
Each mirror file quotes a code line, then says what it does to numbers, then gives a tiny example.

## The one idea the whole folder implements

A language model is trained to predict the next token. Given a token list `t = [t0, t1, ..., t_{n-1}]`:

```
x = t[0 : n-1]      (inputs)    x_i = t_i
y = t[1 : n]        (targets)   y_i = t_{i+1}
```

So position `i` of the model sees `x_0..x_i` and is graded on guessing `y_i`. Everything else in this folder is plumbing to produce many `(x, y)` pairs and stack them into rectangular batches.

## Pipeline, in order (training path)

```
JSONL text line
  -> tokenizer.encode(text)            [src/tokenizer]  text -> [BOS, ids..., EOS]
  -> keep if 2 <= len <= max_seq_len   dataset.py / prepare_packed_dataset.py
  -> shuffle + split 90/5/5            dataset.py       (or packed *_idx.npy)
  -> __getitem__: shift by one         (x, y), 1-D tensors, length n-1
  -> collate_fn: pad + mask            dataloader.py    X, Y, M all (B, T)
  -> trainer: model(X, attention_mask=M), loss(logits, Y)   [src/training]
```

Tensor shapes at the exit of this folder, with `B` = batch size, `T` = longest `x` in the batch:

| name | shape | dtype | meaning |
|---|---|---|---|
| `X` input_ids | (B, T) | long | tokens fed to the model |
| `Y` target_ids | (B, T) | long | the same sequence shifted left by one |
| `M` attention_mask | (B, T) | long | 1 = real token, 0 = padding |

## Files

- [`__init__.md`](__init__.md): what the package exports and who really imports what.
- [`dataset.md`](dataset.md): text -> ids -> `(x, y)`, split math. Used by training (raw JSONL path).
- [`packed_dataset.md`](packed_dataset.md): the same `(x, y)` but read from a flat binary file by offset. The path the configs actually use.
- [`dataloader.md`](dataloader.md): batching, padding, mask, optional bucketing, dataset stats.
- [`sft_dataset.md`](sft_dataset.md): the one-function instruction prompt formatter.

## Inference note

Inference does not use this folder at all. `generation/generator.py` calls `tokenizer.encode` on the prompt directly. The only thing inference shares with the data path is the BOS/EOS convention and `pad_token_id`.
