"""src/training/rl/grpo.py -- the loss (DeepSeekMath, one on-policy update per batch)."""
import torch

def grpo_loss(lp, lp_ref, rewards, mask, beta=0.04):
    """lp, lp_ref, mask: (G, N).  rewards: (G,).  Returns scalar loss and mean KL."""
    A = (rewards - rewards.mean()) / (rewards.std() + 1e-4)          # better than my siblings? (G,)
    d = lp_ref - lp
    kl = torch.exp(d) - d - 1                                         # k3 estimator: >= 0, 0 when equal
    per_token = -(A.unsqueeze(1) * lp) + beta * kl                    # push up good paths, stay near ref
    per_seq = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)    # average over each answer's tokens
    mean_kl = ((kl * mask).sum() / mask.sum().clamp(min=1)).detach()
    return per_seq.mean(), mean_kl
