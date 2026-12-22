"""REASONING: G attempts at one question."""
import torch


@torch.no_grad()
def rollout(model, prompt_ids, G=8, max_new_tokens=96, temperature=1.0, eos_id=2):
    """Sample G answers to the same prompt.

    Returns
      seqs: (G, P + N)  prompt + answer tokens
      mask: (G, N)      1 for answer tokens up to and including the first EOS, 0 after it
    """
    device = next(model.parameters()).device
    inp = torch.tensor([prompt_ids] * G, device=device)   # same prompt G times = one batch
    seqs = model.generate(inp, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=True)
    answer = seqs[:, len(prompt_ids):]                    # (G, N)
    is_eos = (answer == eos_id).long()
    after_first_eos = (is_eos.cumsum(dim=1) - is_eos) > 0  # True only AFTER the first EOS
    return seqs, (~after_first_eos).float()


@torch.no_grad()
def rollout_many(model, prompts, G=16, max_new_tokens=96, temperature=1.0, eos_id=2):
    """REASONING v2: G attempts at EACH of several questions, all in ONE generate() call.

    prompts: list of token-id lists that all have the SAME length (so no padding is needed).
    Returns one (seqs (G, P + N), mask (G, N)) pair per question, like rollout().
    """
    device = next(model.parameters()).device
    inp = torch.tensor([p for p in prompts for _ in range(G)], device=device)   # (questions * G, P)
    seqs = model.generate(inp, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=True)
    answer = seqs[:, inp.size(1):]
    is_eos = (answer == eos_id).long()
    mask = (~((is_eos.cumsum(dim=1) - is_eos) > 0)).float()                       # 1 up to and incl. the first EOS
    return [(seqs[q * G:(q + 1) * G], mask[q * G:(q + 1) * G]) for q in range(len(prompts))]
