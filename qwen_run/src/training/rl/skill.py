"""REASONING v4: measure the skill behind the answer: can the model count ONE line?"""
import torch
import torch.nn.functional as F

from src.training.rl.process_rewards import token_pieces
from src.training.rl.process_rewards_v3 import gold_counts
from src.training.rl.utils import prompt_ids


def _with_correct_steps(tokenizer, data):
    """question + correct steps -> (token ids, where each count is picked, true counts)"""
    out = []
    for ex in data:
        p = prompt_ids(tokenizer, ex["prompt"])
        c = tokenizer.encode(ex["completion"], add_special_tokens=False)
        # the token right after " has" picks the count: " " (then "0") for 0, " 1" for 1, " 2" for 2 ...
        places = [len(p) + k + 1 for k, piece in enumerate(token_pieces(tokenizer, c)) if piece == " has"]
        out.append((p + c, places, gold_counts(ex["completion"])))
    return out


@torch.no_grad()
def _logits(model, rows):
    """token id lists of different lengths -> logits (padding goes at the end, so it changes nothing)"""
    longest = max(len(r) for r in rows)
    ids = torch.tensor([r + [0] * (longest - len(r)) for r in rows], device=next(model.parameters()).device)
    model.eval()
    return model(ids)[0]


def line_skill(model, tokenizer, data, batch=32):
    """The correct steps are already written; the model only picks the next count, for every line.

    Returns (share right on lines WITH the word, share right on lines WITHOUT it).
    Always writing 0 gives (0.0, 1.0). A guessing model can only trade one for the other.
    Both go up only if the model really looks at the line. One forward pass, so it is quick.
    """
    with_word, without = [], []
    items = _with_correct_steps(tokenizer, data)
    for b in range(0, len(items), batch):
        chunk = items[b:b + batch]
        best = _logits(model, [row for row, _, _ in chunk]).argmax(-1).tolist()   # the most likely next token everywhere
        for g, (row, places, truth) in enumerate(chunk):
            for place, count in zip(places, truth):
                (with_word if count > 0 else without).append(best[g][place - 1] == row[place])
    return sum(with_word) / max(len(with_word), 1), sum(without) / max(len(without), 1)


def finds_the_line(model, tokenizer, data, batch=32):
    """Questions where the word appears once: is "it is here" more likely on the line that really has it?
    0.5 = no idea, 1.0 = always (the usual AUC score). It moves before the scores above do."""
    zero_token = tokenizer.encode(" 0", add_special_tokens=False)[0]              # the " " before a 0
    items = [x for x in _with_correct_steps(tokenizer, data) if sum(x[2]) == 1]
    groups = {}                                                                   # (lines, line number) -> scores
    for b in range(0, len(items), batch):
        chunk = items[b:b + batch]
        logits = _logits(model, [row for row, _, _ in chunk])
        for g, (_, places, truth) in enumerate(chunk):
            for k in range(truth.index(1) + 1):                                   # up to the line that has the word
                p_zero = F.softmax(logits[g, places[k] - 1].float(), dim=-1)[zero_token].item()
                groups.setdefault((len(truth), k), []).append((1 - p_zero, truth[k] == 1))
    wins = pairs = 0
    for scores in groups.values():                                                # compare only the same line number
        here = [s for s, yes in scores if yes]
        not_here = [s for s, yes in scores if not yes]
        wins += sum((x > y) + 0.5 * (x == y) for x in here for y in not_here)
        pairs += len(here) * len(not_here)
    return wins / max(pairs, 1)
