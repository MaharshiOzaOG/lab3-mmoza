"""REASONING: how likely did the model find its own answer tokens?"""
import torch.nn.functional as F


def completion_logprobs(model, seqs, prompt_len, temperature=1.0):
    """seqs (G, L) -> (G, N): log p(token t | tokens before t), for every answer token.

    temperature: v3 passes the sampling temperature, so the scores match how the answers were sampled
    (v1 and v2 always sampled at 1.0, where this changes nothing).
    """
    logits, _ = model(seqs)                               # (G, L, V)
    logits = logits[:, prompt_len - 1:-1].float()         # the logit at position t predicts token t+1
    logp = F.log_softmax(logits / temperature, dim=-1)    # (G, N, V)
    target = seqs[:, prompt_len:]                         # (G, N) the tokens it actually wrote
    return logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)  # (G, N) pick each written token's log prob
