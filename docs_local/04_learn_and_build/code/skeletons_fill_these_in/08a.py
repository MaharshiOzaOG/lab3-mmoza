# src/data/sft_dataset.py  (add under format_sft_prompt)
class ReasoningSFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_len=512, pad_token_id=0):
        self.items = []
        for line in open(jsonl_path, encoding="utf-8"):
            ex = json.loads(line)
            p = ...                    # TODO: prompt ids (no BOS/EOS: your model never saw them)
            c = ...                    # TODO: completion ids + [EOS]  (so the model learns to STOP)
            ids = (p + c)[:max_len + 1]
            inp, tgt = ...             # TODO: the usual one-token shift
            ...                        # TODO: hide the prompt from the loss. Hint: what does
                                       #       LanguageModelingLoss already ignore?
            self.items.append((inp, tgt))
