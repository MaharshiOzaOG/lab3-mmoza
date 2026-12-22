r"""REASONING v3: the per-step reward, fixed after the v2 tests.

v2 (process_rewards.py, kept as it was) made dev accuracy DROP (65.0% -> 57.6%, and 33.5% with a
stronger step weight). An independent review found three causes; v3 fixes each one:
  1. v2 matched steps by their ORDER. One skipped or broken step shifted every later step,
     so correct lines were graded as wrong.          v3: match by the LINE NUMBER the step writes.
  2. v2 put one score on the WHOLE step. After a wrong count, the correct ", total t." tokens
     were pushed down too.                           v3: grade the count and the total SEPARATELY,
                                                         each only on its own digits.
  3. v2 graded the total against the attempt's OWN (maybe wrong) count, so the step reward could
     prefer an attempt whose final answer was wrong. v3: the total is right when it goes up by the
                                                         TRUE count. All totals right = answer right.
Advantage = this attempt's score minus the average of all attempts at the same line
(no division by the spread: one unlucky sample no longer gets a huge push).

    <think> line 1 has 0, total 0. line 2 has 1, total 1. </think> Answer: 1
                       ^        ^            ^        ^
                     count    total        count    total      <- the only tokens a step grades
"""
import re

import torch

# Loose on purpose: a slightly broken step ("line 2 has 1,total 1") is still found and graded.
STEP = re.compile(r"line\s*(\d+)\s*has\s*(\d+)\s*,?\s*total\s*(\d+)\s*\.?")


def gold_counts(completion):
    """The program-written trace -> the true count of each line, e.g. [0, 1, 0]."""
    return [int(c) for _, c, _ in STEP.findall(completion)]


def grade_steps(text, truth):
    """One attempt -> one dict per step it wrote.

    line:      the line number the step writes
    real:      is that line in the passage at all?
    count_ok:  count == true count of that line
    total_ok:  total - (total before) == true count of that line
    count_span, total_span: where the count / total digits are in the text
    """
    steps = []
    total_before = 0
    for m in STEP.finditer(text):
        line, count, total = (int(x) for x in m.groups())
        real = 1 <= line <= len(truth)
        steps.append({
            "line": line,
            "real": real,
            "count_ok": real and count == truth[line - 1],
            "total_ok": real and total - total_before == truth[line - 1],
            "count_span": m.span(2),
            "total_span": m.span(3),
        })
        total_before = total
    return steps


def put_on_tokens(A, g, pieces, span, value):
    """Add value to every token of attempt g that overlaps the character span (start, end)."""
    start, end = span
    pos = 0                                       # character position where the current token starts
    for k, piece in enumerate(pieces):
        if pos < end and pos + len(piece) > start:
            A[g, k] += value
        pos += len(piece)


def step_advantages(all_steps, all_pieces, N):
    """Per-line advantages, put only on the count and total digits.

    all_steps:  for each of the G attempts, the list from grade_steps()
    all_pieces: for each attempt, the text of each of its answer tokens
    N:          number of answer positions
    Returns A_step (G, N). Every other token gets 0.
    """
    G = len(all_steps)
    A = torch.zeros(G, N)
    by_line = {}                                  # line number -> [(attempt, step), ...]
    for g, steps in enumerate(all_steps):
        for st in steps:
            by_line.setdefault(st["line"], []).append((g, st))
    for items in by_line.values():
        for ok, span in [("count_ok", "count_span"), ("total_ok", "total_span")]:
            scores = [float(st[ok]) for _, st in items]
            average = sum(scores) / len(scores)   # how the attempts did at this line, on average
            for (g, st), score in zip(items, scores):
                adv = score - average if st["real"] else -1.0   # a line not in the passage is always wrong
                put_on_tokens(A, g, all_pieces[g], st[span], adv)
    return A
