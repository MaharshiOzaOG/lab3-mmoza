"""src/training/rl/rewards.py -- the checker replaces a human grader."""
import re

ANSWER = re.compile(r"</think>\s*Answer:\s*(-?\d+)")

def reward(text: str, truth: int) -> float:
    m = ANSWER.search(text)
    correct = 1.0 if (m and int(m.group(1)) == int(truth)) else 0.0
    well_formed = 0.1 if (text.lstrip().startswith("<think>") and m) else 0.0
    return correct + well_formed
