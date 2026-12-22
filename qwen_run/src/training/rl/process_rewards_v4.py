r"""REASONING v4: find the FIRST MISTAKE of every attempt, and learn exactly there.

The program knows the one correct text for every question (it can count). So for each attempt it can say:
right up to here, and this token is the first wrong one.

    correct:    2. Miss Lucy helped Timmy with his (1) homework.
    attempt 1:  2. Miss Lucy helped Timmy with his (1) homework.      right at this place
    attempt 2:  2. Miss Lucy helped Timmy with his homework.          first mistake: no (1) after "his"
                                                  ^
GRPO, at that one place: compare all attempts that got that far.
    right there = 1, wrong there = 0, advantage = that minus their average
So attempt 1 is pushed up at "(1)" and attempt 2 is pushed down at "homework". Nothing else is touched.
Tokens before a mistake were right, and tokens after it are not judged: they only follow from the mistake.

Before (v2, v3): the line counts were graded, but the model could not read the lines yet, so writing 0
everywhere was the easiest way to earn reward. Now the reward only pays for a place where some attempts
are right and others are wrong.
The final answer is graded as always (rewards.py). Works for both kinds of steps (short and marked).
"""
import torch


def first_mistake(written, correct):
    """Position of the first token that differs from the correct ones. None = everything is right.
    Both lists end with EOS."""
    for k in range(min(len(written), len(correct))):
        if written[k] != correct[k]:
            return k
    return None if len(written) == len(correct) else min(len(written), len(correct)) - 1


def step_advantages(attempts, correct, N):
    """All attempts at one question (lists of token ids) -> advantages (attempts, N)."""
    A = torch.zeros(len(attempts), N)
    mistakes = [first_mistake(written, correct) for written in attempts]
    for k in {m for m in mistakes if m is not None}:
        got_here = [g for g, m in enumerate(mistakes) if m is None or m >= k]
        average = sum(mistakes[g] != k for g in got_here) / len(got_here)   # share that is right at place k
        for g in got_here:
            A[g, k] = float(mistakes[g] != k) - average
    return A, mistakes
