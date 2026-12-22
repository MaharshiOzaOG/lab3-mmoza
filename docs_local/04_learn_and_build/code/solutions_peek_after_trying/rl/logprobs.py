"""src/training/rl/logprobs.py -- how likely did the model find its own tokens?"""
import torch.nn.functional as F

def completion_logprobs(model, seqs, prompt_len):
    """seqs (G, L). Returns (G, N): log p(token_t | tokens < t) for every completion token."""
    logits, _ = model(seqs)                                           # (G, L, V)
    logits = logits[:, prompt_len - 1:-1].float()                     # logit at t predicts token t+1
    logp = F.log_softmax(logits, dim=-1)
    target = seqs[:, prompt_len:]                                     # (G, N)
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
