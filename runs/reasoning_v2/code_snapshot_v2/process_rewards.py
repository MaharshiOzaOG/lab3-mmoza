r"""REASONING v2: a richer reward that checks every step (a "process reward").

The v1 reward only looked at the final number. But the program can check every small step too:
    <think> line 1 has 0, total 0. line 2 has 1, total 1. </think> Answer: 1
For each step "line i has c, total t." it checks two things:
    count:  is c the true count of the word in line i?
    total:  is t = (total before) + c ?          (the adding)
So a step scores 0, 1 or 2.

GRPO idea, used per step: compare step i of this attempt with step i of the other attempts
for the same question. Better than their average: the tokens of that step are pushed up.
Worse: pushed down. Tokens of other steps are not touched by it.
So a wrong line is corrected exactly where it went wrong.
"""
import re

import torch

STEP = re.compile(r"line (\d+) has (\d+), total (\d+)\.")


def gold_counts(completion):
    """The program-written trace -> the true count of each line, e.g. [0, 1, 0]."""
    return [int(c) for _, c, _ in STEP.findall(completion)]


def score_steps(text, truth):
    """One attempt -> a list with one (score, start, end) per step it wrote.

    score: 0, 1 or 2 (count right + total right).
    start, end: where the step sits in the text (character positions).
    """
    steps = []
    total_before = 0
    for i, m in enumerate(STEP.finditer(text)):
        line, count, total = (int(x) for x in m.groups())
        count_ok = i < len(truth) and line == i + 1 and count == truth[i]
        total_ok = total == total_before + count
        total_before = total
        steps.append((int(count_ok) + int(total_ok), m.start(), m.end()))
    return steps


def token_pieces(tokenizer, ids):
    """Token ids -> the text of each token. Joined together they give the whole answer text."""
    return [tokenizer.decode([i]) for i in ids]


def step_advantages(all_steps, all_pieces, N):
    """Per-step GRPO advantages, put on the tokens of each step.

    all_steps:  for each of the G attempts, the list from score_steps()
    all_pieces: for each attempt, the text of each of its answer tokens
    N:          number of answer positions in the rollout tensor
    Returns A_step of shape (G, N). Tokens outside any step get 0.
    """
    G = len(all_steps)
    A = torch.zeros(G, N)
    most_steps = max(len(s) for s in all_steps)
    for i in range(most_steps):
        who = [g for g in range(G) if len(all_steps[g]) > i]       # attempts that wrote a step i
        if len(who) < 2:
            continue
        scores = torch.tensor([float(all_steps[g][i][0]) for g in who])
        if scores.std() == 0:
            continue                                                # all the same: nothing to learn here
        adv = (scores - scores.mean()) / (scores.std() + 1e-4)       # better or worse than the others' step i
        for a, g in zip(adv.tolist(), who):
            _, start, end = all_steps[g][i]
            pos = 0                                                 # character position of the current token
            for k, piece in enumerate(all_pieces[g]):
                if pos < end and pos + len(piece) > start:          # this token is part of step i
                    A[g, k] = a
                pos += len(piece)
    return A
