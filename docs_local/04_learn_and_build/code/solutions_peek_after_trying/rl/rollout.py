"""src/training/rl/rollout.py -- G attempts at one question."""
import torch

@torch.no_grad()
def rollout(model, prompt_ids, G=8, max_new_tokens=96, temperature=1.0, eos_id=2):
    """Returns seqs (G, P+N) and mask (G, N): 1 for completion tokens up to and incl. the first EOS."""
    device = next(model.parameters()).device
    inp = torch.tensor([prompt_ids] * G, device=device)       # same prompt G times = one batch
    seqs = model.generate(inp, max_new_tokens=max_new_tokens, temperature=temperature,
                          do_sample=True)                     # uses your KV cache
    comp = seqs[:, len(prompt_ids):]
    is_eos = (comp == eos_id).long()
    after_first_eos = (is_eos.cumsum(dim=1) - is_eos) > 0
    return seqs, (~after_first_eos).float()
