"""REASONING: the GRPO loss (DeepSeekMath), one update per batch of attempts."""
import torch


def grpo_loss(lp, lp_ref, rewards, mask, beta=0.04):
    """lp, lp_ref, mask: (G, N).  rewards: (G,).  Returns the loss and the mean KL.

    Advantage A: how much better each attempt is than the group average.
    A > 0: make its tokens more likely. A < 0: less likely.
    KL term: stay close to the frozen reference model, so the text does not fall apart.
    """
    A = (rewards - rewards.mean()) / (rewards.std() + 1e-4)    # (G,)
    d = lp_ref - lp
    kl = torch.exp(d) - d - 1                                   # (G, N) "k3" estimate: >= 0, 0 when equal
    per_token = -(A.unsqueeze(1) * lp) + beta * kl              # (G, N)
    per_seq = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)  # average over each answer's tokens
    mean_kl = ((kl * mask).sum() / mask.sum().clamp(min=1)).detach()
    return per_seq.mean(), mean_kl


def grpo_token_loss(lp, lp_ref, A, mask, beta=0.04, length=None):
    """REASONING v2: same as grpo_loss, but the advantage is given for every token.

    lp, lp_ref, A, mask: all (G, N). A comes from the final answer (one number per attempt)
    plus the per-step advantages from process_rewards.py (v2) or process_rewards_v3.py (v3).
    length: v3 divides every answer by the SAME number (e.g. 64) instead of its own length,
            so a token counts the same in a short and a long answer ("Dr. GRPO"). None = v2.
    """
    d = lp_ref - lp
    kl = torch.exp(d) - d - 1                                       # (G, N) stay close to the reference
    per_token = -(A * lp) + beta * kl                               # (G, N)
    if length is None:
        per_seq = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)  # v2: average over each answer's tokens
    else:
        per_seq = (per_token * mask).sum(1) / length                # v3: same divisor for every answer
    mean_kl = ((kl * mask).sum() / mask.sum().clamp(min=1)).detach()
    return per_seq.mean(), mean_kl
