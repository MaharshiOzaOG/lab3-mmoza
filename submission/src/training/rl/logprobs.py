"""REASONING: how likely did the model find its own answer tokens?"""
import torch.nn.functional as F


def completion_logprobs(model, seqs, prompt_len):
    """seqs (G, L) -> (G, N): log p(token t | tokens before t), for every answer token."""
    logits, _ = model(seqs)                               # (G, L, V)
    logits = logits[:, prompt_len - 1:-1].float()         # the logit at position t predicts token t+1
    logp = F.log_softmax(logits, dim=-1)                  # (G, N, V)
    target = seqs[:, prompt_len:]                         # (G, N) the tokens it actually wrote
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # (G, N) pick each written token's log prob
