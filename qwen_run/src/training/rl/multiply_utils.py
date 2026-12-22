"""MULTIPLY: how long the model may write. Used only by the multiplication scripts."""
from src.training.rl.utils import prompt_ids


def answer_limit(tokenizer, data, room=512):
    """The longest correct answer + 10 tokens. With the old fixed limit (170) every 3x3 answer was cut off."""
    longest = max(len(tokenizer.encode(ex["completion"], add_special_tokens=False)) for ex in data)
    question = max(len(prompt_ids(tokenizer, ex["prompt"])) for ex in data)
    assert question + longest + 10 <= room, "question + answer do not fit in the model"
    return longest + 10
