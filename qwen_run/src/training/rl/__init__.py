"""REASONING: GRPO reinforcement learning with a checkable reward.

rewards.py   the checker: is the answer right, is the format right
rollout.py   G attempts at one question (sampling)
logprobs.py  how likely the model finds each token of its own attempts
grpo.py      the GRPO loss (better than the group average -> push up)
utils.py     load a checkpoint, build a prompt, measure accuracy
"""
