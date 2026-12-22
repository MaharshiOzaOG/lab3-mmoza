#!/usr/bin/env python3
r"""REASONING v5: does the model really count, or does it guess? Three tests, on stories it has never seen.

  Test 1  fair questions   every word is asked equally often with 0, 1, 2 and 3, so guessing scores 25%
  Test 2  changed story    take ONE copy of the word out: the answer must go down by exactly 1
                           put ONE more copy in:          the answer must go up by exactly 1
                           take a DIFFERENT word out:     the answer must stay the same
  Test 3  steps            every step the model writes is checked, not only the final number

Prints the scores and saves them, with examples, for the web page (scripts\proof_page.py).

usage (from the project folder), one or more  name|checkpoint|kind of steps (short or marked):
  .venv\Scripts\python.exe scripts\prove_reasoning.py --models "Old SFT|checkpoints\reasoning_quick_sft\best_model.pt|short" "New SFT|checkpoints\reasoning_sft_marked\best_model.pt|marked"
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_marked_steps import asked_word, marked_completion
from make_reasoning_data import count_word
from src.tokenizer.loading import load_tokenizer
from src.training.rl.rewards import parse_answer
from src.training.rl.utils import load_jsonl, load_model, write_batched


def story_lines(prompt):
    """Question text -> the story lines without their numbers."""
    return [line.split(". ", 1)[1] for line in prompt.split("\nQuestion:")[0].split("\n")]


def build(lines, word, kind):
    """Story lines + asked word -> a question with the correct steps (kind: short or marked)."""
    story = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(lines))
    prompt = f"{story}\nQuestion: How many times does the word \"{word}\" appear?\n"
    if kind == "marked":
        completion, answer = marked_completion(prompt)
        return {"prompt": prompt, "completion": completion, "answer": answer}
    steps, total = [], 0
    for i, s in enumerate(lines):
        c = count_word(word, s)
        total += c
        steps.append(f"line {i + 1} has {c}, total {total}.")
    return {"prompt": prompt, "completion": "<think> " + " ".join(steps) + f" </think> Answer: {total}", "answer": total}


def take_out(lines, pattern, rng):
    """The story without ONE of the words that match the pattern (picked at random)."""
    places = [(i, m.span()) for i, s in enumerate(lines) for m in re.finditer(pattern, s, re.IGNORECASE)]
    i, (start, end) = rng.choice(places)
    changed = (lines[i][:start] + lines[i][end:]).replace("  ", " ").strip()
    return lines[:i] + [changed] + lines[i + 1:]


def put_in(lines, word, rng):
    """The story with ONE more copy of the word, between two words of a random line."""
    i = rng.randrange(len(lines))
    words = lines[i].split(" ")
    k = rng.randint(1, max(len(words) - 1, 1))
    return lines[:i] + [" ".join(words[:k] + [word] + words[k:])] + lines[i + 1:]


def changed_stories(data, kind, rng):
    """For every question: (one copy out, one copy in, a different word out). None if not possible."""
    out, more, other = [], [], []
    top = max(ex["answer"] for ex in data)                       # never ask for more copies than the training had
    for ex in data:
        lines, word = story_lines(ex["prompt"]), asked_word(ex["prompt"])
        out.append(build(take_out(lines, rf"\b{word}\b", rng), word, kind) if ex["answer"] >= 1 else None)
        more.append(build(put_in(lines, word, rng), word, kind) if ex["answer"] < top else None)
        different = sorted({w for w in re.findall(r"\b[a-z]{2,}\b", " ".join(lines).lower()) if w != word})
        other.append(build(take_out(lines, rf"\b{rng.choice(different)}\b", rng), word, kind))
    return out, more, other


def share(xs):
    return sum(xs) / max(len(xs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", default="output/reasoning_fair/test.jsonl")
    ap.add_argument("--n", type=int, default=1000, help="questions for test 1 and 3")
    ap.add_argument("--n_changed", type=int, default=400, help="questions for test 2 (each one is asked 3 more times)")
    ap.add_argument("--out", default="runs/reasoning_v5/proof.json")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
    fair = load_jsonl(a.data)[: a.n]
    results = []
    for spec in a.models:
        name, path, kind = spec.split("|")
        model, _ = load_model(path, dev)
        questions = [build(story_lines(ex["prompt"]), asked_word(ex["prompt"]), kind) for ex in fair]
        assert [q["answer"] for q in questions] == [ex["answer"] for ex in fair]
        few = questions[: a.n_changed]
        changed = changed_stories(few, kind, random.Random(0))       # the same changes for every model

        texts = write_batched(model, tok, questions)
        answers = [parse_answer(t) for t in texts]
        right = [y == q["answer"] for y, q in zip(answers, questions)]
        steps = [t.strip() == q["completion"] for t, q in zip(texts, questions)]
        res = {"name": name, "checkpoint": path, "n": len(questions), "right": share(right), "every_step": share(steps),
               "steps_when_right": share([s for s, r in zip(steps, right) if r]), "by_answer": {}}
        for true in range(4):
            res["by_answer"][true] = share([r for r, q in zip(right, questions) if q["answer"] == true])

        examples = []
        for what, wanted, qs in [("taken_out", -1, changed[0]), ("put_in", 1, changed[1]), ("other_word", 0, changed[2])]:
            asked = [i for i, q in enumerate(qs) if q is not None]
            new_texts = write_batched(model, tok, [qs[i] for i in asked])
            new = [parse_answer(t) for t in new_texts]
            ok = [y is not None and answers[i] is not None and y - answers[i] == wanted for i, y in zip(asked, new)]
            both = [y == qs[i]["answer"] and right[i] for i, y in zip(asked, new)]
            res[what] = {"n": len(asked), "changed_as_it_should": share(ok), "both_answers_right": share(both),
                         "right": share([y == qs[i]["answer"] for i, y in zip(asked, new)])}
            examples.append({i: {"prompt": qs[i]["prompt"], "text": t, "answer": qs[i]["answer"]} for i, t in zip(asked, new_texts)})
        in_all = [i for i in range(len(few)) if i in examples[0] and i in examples[1]][:12]
        res["examples"] = [{"original": {"prompt": few[i]["prompt"], "text": texts[i], "answer": few[i]["answer"]},
                            "taken_out": examples[0][i], "put_in": examples[1][i]} for i in in_all]
        results.append(res)

        print(f"\n===== {name} =====   {path}")
        print(f"Test 1  fair questions: right {res['right']:.3f} of {res['n']}   (guessing: 0.250)")
        print("        by true count:  " + "   ".join(f"{k}: {v:.3f}" for k, v in res["by_answer"].items()))
        print(f"Test 2  one copy taken out: answer goes down by 1   {res['taken_out']['changed_as_it_should']:.3f} of {res['taken_out']['n']}")
        print(f"        one copy put in:    answer goes up by 1     {res['put_in']['changed_as_it_should']:.3f} of {res['put_in']['n']}")
        print(f"        different word out: answer stays the same   {res['other_word']['changed_as_it_should']:.3f} of {res['other_word']['n']}")
        print(f"Test 3  every step right: {res['every_step']:.3f}   (among right answers: {res['steps_when_right']:.3f})", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"\nsaved {a.out}\nDONE")


if __name__ == "__main__":
    main()
