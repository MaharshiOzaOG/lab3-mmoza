class ReasoningSFTDataset(Dataset):
    """(prompt, completion) pairs -> (input_ids, target_ids) for the EXISTING Trainer.

    Loss masking trick: the Trainer's loss already ignores target == pad_token_id (0),
    so we write 0 into every target that belongs to the prompt. The model is graded
    only on the tokens it must produce: <think> ... </think> Answer: N <EOS>.
    """

    def __init__(self, jsonl_path, tokenizer, max_len=512, pad_token_id=0):
        self.items = []
        for line in open(jsonl_path, encoding="utf-8"):
            ex = json.loads(line)
            p = tokenizer.encode(ex["prompt"], add_special_tokens=False)
            c = tokenizer.encode(ex["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = (p + c)[:max_len + 1]
            inp = torch.tensor(ids[:-1])
            tgt = torch.tensor(ids[1:])
            tgt[: len(p) - 1] = pad_token_id        # positions that predict prompt tokens: no loss
            self.items.append((inp, tgt))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]
