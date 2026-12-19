# `src/data/sft_dataset.py`: instruction prompt formatter (optional / Part 3)

## `format_sft_prompt(instruction, input_text="") -> str` (sft_dataset.py:6)

No class, no tensors. String math only.

```python
instruction = instruction.strip()        # line 8
input_text  = input_text.strip()         # line 9
if input_text:
    return f"Instruction: {instruction}\nInput: {input_text}\nResponse:"
return f"Instruction: {instruction}\nResponse:"
```

Examples:
- `("Add 2 and 3", "")` -> `"Instruction: Add 2 and 3\nResponse:"`
- `("Translate", "hello")` -> `"Instruction: Translate\nInput: hello\nResponse:"`

Why it matters for a **decoder-only** model: there is no separate encoder for the instruction. The "question" and the "answer" are one token stream. The prompt text ends in `Response:` and the model simply continues the stream. Training text is `prompt + " " + response`; inference text is just `prompt`, and the model's continuation is the answer.

## Where it connects
- Sole caller: `scripts/download_sft_dataset.py:30` (import), `:54` (call). The script builds `full_text = f"{prompt} {response.strip()}"` (:58), tokenizes with `add_special_tokens=False` and adds BOS/EOS by hand (:59-60) to check the length against `max_seq_len`.
- The resulting JSONL then goes through the normal `dataset.py` / `packed_dataset.py` shift. There is **no SFT-specific dataset class**: SFT examples are ordinary `text` lines. See configs `configs/optional/sft_*.yaml`.
- Inference does not call it. `generation/generator.py` takes a raw prompt string.

## Where new functionality goes
- **PLACEHOLDER: prompt-only loss masking.** To train only on the response, the dataset must return a third tensor `loss_mask` (0 on prompt tokens, 1 on response tokens) and the loss must multiply by it. Neither exists yet. The cut point is `len(tokenizer.encode(prompt))`.
- **PLACEHOLDER: RAG prompt template.** A retrieval prompt would be a sibling function here, e.g. `"Context: {chunks}\nQuestion: {q}\nAnswer:"`. Not implemented.
- **PLACEHOLDER: chat/reasoning formats** (role tokens, a thinking section). Not implemented.
