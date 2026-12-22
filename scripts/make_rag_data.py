#!/usr/bin/env python3
"""Make the RAG knowledge base and the RAG question/answer data.

Knowledge base: one short "fact card" per made-up person, in TinyStories-style English, e.g.
    Lily Oak is a child who lives in Pebble Bay. Lily Oak has a pet dog named Spot. ...
The facts are random, so the model can NOT know them from pre-training:
it can only answer if retrieval puts the right card in the prompt.

Questions: 6 per person ("What is the name of Lily Oak's pet?" -> "Spot").
Train and test use DIFFERENT people, so test checks reading the context, not memory.

Writes  output/rag/corpus.txt   (the knowledge base, cards split by blank lines)
        output/rag/train.jsonl  output/rag/test.jsonl   ({"question", "answer", "chunk"})

Usage:  .venv\\Scripts\\python.exe scripts\\make_rag_data.py
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag.chunk import chunk_text  # noqa: E402

FIRST_NAMES = ["Lily", "Tom", "Ben", "Mia", "Sam", "Anna", "Sue", "Tim", "Lucy", "Jack",
               "Emma", "Leo", "Zoe", "Kim", "Bob", "Amy", "Dan", "Ella", "Finn", "Grace",
               "Jake", "Lola", "Mark", "Nina", "Owen", "Rosa", "Ryan", "Sara", "Toby", "Ruby",
               "Jill", "Pete", "Rose", "Kate", "Nick", "Molly", "Eli", "Ivy", "Joe", "Max"]
LAST_NAMES = ["Oak", "Stone", "Hill", "Brook", "Wood", "Bell", "Fox", "Lake", "Moss", "Field",
              "Snow", "Reed", "Bloom", "Berry", "Pine", "Cloud", "Frost", "Marsh", "Wells", "Hart",
              "Lane", "Rock", "Shore", "Vale", "Dale", "Gale", "Birch", "Ash", "Holt", "Cole"]
PET_NAMES = ["Spot", "Fluffy", "Buddy", "Coco", "Daisy", "Rex", "Bubbles", "Pip", "Sunny", "Biscuit",
             "Pepper", "Shadow", "Muffin", "Ziggy", "Peanut", "Teddy", "Bingo", "Lucky", "Socks", "Patch"]
ANIMALS = ["dog", "cat", "bird", "fish", "bunny", "frog", "turtle", "duck", "mouse", "pony"]
COLORS = ["red", "blue", "green", "yellow", "pink", "purple", "orange", "white", "black", "brown"]
FOODS = ["apples", "cake", "cookies", "soup", "pizza", "bananas", "carrots", "ice cream",
         "pancakes", "grapes", "bread", "cheese"]
TOWNS = ["Maple Town", "Pebble Bay", "Willow Creek", "Honey Farm", "Tulip Park", "Cozy Cove",
         "Sandy Beach", "Puddle Port", "Clover Meadow", "Teapot Town", "Button Bay", "Acorn Village"]


def make_person(name, everyone, rng):
    """Random facts for one person."""
    return {
        "name": name,
        "town": rng.choice(TOWNS),
        "animal": rng.choice(ANIMALS),
        "pet": rng.choice(PET_NAMES),
        "color": rng.choice(COLORS),
        "food": rng.choice(FOODS),
        "friend": rng.choice([other for other in everyone if other != name]),
    }


def card_text(p, rng):
    """Fact card. The first sentence stays first; the others are shuffled,
    so the model must find the fact by its words, not by its position."""
    n = p["name"]
    first = f"{n} is a child who lives in {p['town']}."
    others = [
        f"{n} has a pet {p['animal']} named {p['pet']}.",
        f"The favorite color of {n} is {p['color']}.",
        f"{n} likes to eat {p['food']}.",
        f"The best friend of {n} is {p['friend']}.",
    ]
    rng.shuffle(others)
    return " ".join([first] + others)


def questions_for(p):
    """(question, answer) pairs for one person."""
    n = p["name"]
    return [
        (f"What is the name of {n}'s pet?", p["pet"]),
        (f"What kind of pet does {n} have?", p["animal"]),
        (f"What is {n}'s favorite color?", p["color"]),
        (f"What does {n} like to eat?", p["food"]),
        (f"Where does {n} live?", p["town"]),
        (f"Who is {n}'s best friend?", p["friend"]),
    ]


def main():
    parser = argparse.ArgumentParser(description="Make RAG knowledge base + question/answer data")
    parser.add_argument("--out", default="output/rag")
    parser.add_argument("--test_people", type=int, default=120, help="people kept for test only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]   # 40 x 30 = 1200 people
    rng.shuffle(names)
    people = [make_person(n, names, rng) for n in names]

    out = Path(args.out)
    if (out / "corpus.txt").exists():                    # KEEP OLD RUNS: never overwrite existing data
        sys.exit(f"{out} already has RAG data (kept as it is). Use a new --out folder to make new data.")
    out.mkdir(parents=True, exist_ok=True)
    corpus = "\n\n".join(card_text(p, rng) for p in people)
    (out / "corpus.txt").write_text(corpus, encoding="utf-8")

    chunks = chunk_text(corpus, max_words=80)
    assert len(chunks) == len(people), "each card should be exactly one chunk"   # so chunk i = person i

    n_train = len(people) - args.test_people
    for split, ids in [("train", range(n_train)), ("test", range(n_train, len(people)))]:
        rows = []
        for i in ids:
            for question, answer in questions_for(people[i]):
                rows.append({"question": question, "answer": answer, "chunk": i})
        rng.shuffle(rows)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{split}: {len(rows)} questions from {len(ids)} people")

    print(f"corpus: {len(chunks)} chunks -> {out}")
    print("example card:\n" + chunks[0])


if __name__ == "__main__":
    main()
