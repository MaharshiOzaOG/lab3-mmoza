"""REASONING: the checker. It replaces a human grader."""
import re

ANSWER = re.compile(r"</think>\s*Answer:\s*(-?\d+)")


def parse_answer(text):
    """Text after the prompt -> the number after "</think> Answer:", or None."""
    m = ANSWER.search(text)
    return int(m.group(1)) if m else None


def reward(text, truth):
    """1.0 for the right number, plus 0.1 for the right format (<think> ... </think> Answer: N)."""
    answer = parse_answer(text)
    correct = 1.0 if answer == int(truth) else 0.0
    well_formed = 0.1 if (text.lstrip().startswith("<think>") and answer is not None) else 0.0
    return correct + well_formed
