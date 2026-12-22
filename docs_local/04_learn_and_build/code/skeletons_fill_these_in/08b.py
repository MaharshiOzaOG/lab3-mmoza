# src/training/rl/rollout.py
@torch.no_grad()
def rollout(model, prompt_ids, G=8, max_new_tokens=96, temperature=1.0, eos_id=2):
    inp = ...            # TODO: the same prompt G times, one batch
    seqs = ...           # TODO: model.generate(..., do_sample=True)
    comp = seqs[:, len(prompt_ids):]
    mask = ...           # TODO: 1 up to and including the first EOS, 0 after it
    return seqs, mask

# src/training/rl/logprobs.py
def completion_logprobs(model, seqs, prompt_len):
    logits, _ = model(seqs)
    ...                  # TODO: which logit positions predict the completion tokens?
    ...                  # TODO: log_softmax, then gather the tokens that were actually sampled
    return lp            # (G, N)

# src/training/rl/grpo.py
def grpo_loss(lp, lp_ref, rewards, mask, beta=0.04):
    A = ...              # TODO: group-normalised advantage, shape (G,)
    kl = ...             # TODO: exp(lp_ref - lp) - (lp_ref - lp) - 1
    per_token = ...      # TODO: -(A * lp) + beta * kl
    ...                  # TODO: average over each answer's real tokens (mask), then over G
