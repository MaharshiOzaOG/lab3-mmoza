r"""REASONING v4: a reward for every line that cannot be earned by always writing 0.

    <think> line 1 has 0, total 0. line 2 has 1, total 1. </think> Answer: 1
                      ^                      ^
        graded: the ONE token after " has", because there the model picks the count

What changed after v3 (process_rewards_v3.py, kept as it was):
  1. The advantage sits on the token where the count is really CHOSEN. A 0 is two tokens, " " and "0", and the
     choice is already made at the " ". v3 marked only the "0", so choosing 0 was never rewarded or punished.
  2. Lines WITH the word weigh more. Most lines have 0 copies, so "always write 0" is right most of the time.
     With the weight, always writing 0 and always writing 1 are worth the same, so only reading the line pays.
  3. The running total is not graded on its own any more. The model adds correctly almost always
     (in the v3 logs "counts right" and "totals right" are the same number), so there was nothing to learn.

The final answer is graded as before (rewards.py), and GRPO still compares the attempts at one question
with each other: better than their average = pushed up, worse = pushed down.
"""
import re

import torch

STEP = re.compile(r"line\s*(\d+)\s*has(\s*)(\d+)")          # groups: line number, the space, the count


def token_after_has(match, pieces):
    """Index of the token that starts right after "has" (pieces = the text of each token)."""
    position = 0
    for k, piece in enumerate(pieces):
        if position >= match.start(2):
            return k
        position += len(piece)
    return len(pieces) - 1


def zeros_per_one(truths):
    """How many lines with count 0 there are for every line with count 1 (truths = the true counts of each question)."""
    counts = [c for truth in truths for c in truth]
    return counts.count(0) / counts.count(1)


def grade_lines(text, truth, pieces):
    """One attempt -> [(line number, token index, right or not)] for every line it wrote.
    truth: the true count of each line, e.g. [0, 1]."""
    graded = []
    for m in STEP.finditer(text):
        line, count = int(m.group(1)), int(m.group(3))
        in_passage = 1 <= line <= len(truth)
        graded.append((line, token_after_has(m, pieces), in_passage and count == truth[line - 1]))
    return graded


def line_advantages(all_graded, truth, N, weight):
    """All attempts at one question -> (attempts, N): one advantage per line, on its deciding token.

    advantage = right (1 or 0) - how many attempts got this line right, on average
    """
    A = torch.zeros(len(all_graded), N)
    by_line = {}                                            # line number -> [(attempt, token, right)]
    for g, graded in enumerate(all_graded):
        for line, k, right in graded:
            by_line.setdefault(line, []).append((g, k, right))
    for line, items in by_line.items():
        if line > len(truth) or line < 1:                   # a made-up line is always wrong
            for g, k, _ in items:
                A[g, k] = -1.0
            continue
        average = sum(right for _, _, right in items) / len(items)
        for g, k, right in items:
            A[g, k] = (weight if truth[line - 1] > 0 else 1.0) * (right - average)
    return A
