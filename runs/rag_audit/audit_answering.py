#!/usr/bin/env python3
"""RAG audit, part 2: was the model taught to ANSWER, or only to copy one fixed sentence pattern?

Read only. The right passage is always given (alone), so search plays no part here.
  Q1  same fact card, the question asked in other words   ("What is Lily Oak's pet called?")
  Q2  short story-style passages written by hand, natural questions ("How does Tom go to school?")
Score: right if the true answer is inside the model's answer (lowercase), so wording like "by bus" counts.

Usage (from the project folder, under a minute):
    .venv\\Scripts\\python.exe -u runs\\rag_audit\\audit_answering.py --checkpoint checkpoints\\rag_sft_quick\\best_model.pt
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_rag import KEYS, parse_card  # noqa: E402
from src.rag import build_rag_prompt, chunk_text  # noqa: E402

OTHER_QUESTIONS = {                       # same facts, asked in words the model never saw in training
    "pet": "What is {n}'s pet called?",
    "animal": "What animal is {n}'s pet?",
    "color": "Which color does {n} like best?",
    "food": "What food does {n} like?",
    "town": "In which town does {n} live?",
    "friend": "Who is the best friend of {n}?",
}
TRAINED_QUESTIONS = {                     # the training wording, for comparison
    "pet": "What is the name of {n}'s pet?",
    "animal": "What kind of pet does {n} have?",
    "color": "What is {n}'s favorite color?",
    "food": "What does {n} like to eat?",
    "town": "Where does {n} live?",
    "friend": "Who is {n}'s best friend?",
}

STORIES = [   # (passage, question, true answer)
    ("Tom is a boy who lives in a small town. Every day, Tom goes to school by bus. He likes to sit by the window.",
     "How does Tom go to school?", "bus"),
    ("Tom is a boy who lives in a small town. Every day, Tom goes to school by bus. He likes to sit by the window.",
     "Where does Tom like to sit?", "window"),
    ("Mia has a red kite. She flies it in the park with her dad every Sunday.",
     "What color is Mia's kite?", "red"),
    ("Mia has a red kite. She flies it in the park with her dad every Sunday.",
     "Who flies the kite with Mia?", "dad"),
    ("Ben's grandma lives on a farm. She has three cows and a big brown horse named Duke.",
     "What is the name of the horse?", "Duke"),
    ("Ben's grandma lives on a farm. She has three cows and a big brown horse named Duke.",
     "How many cows does Ben's grandma have?", "three"),
    ("Lily lost her blue hat at the beach. Her friend Sam found it under a chair.",
     "Who found Lily's hat?", "Sam"),
    ("Lily lost her blue hat at the beach. Her friend Sam found it under a chair.",
     "Where did Lily lose her hat?", "beach"),
    ("Every morning, Anna eats pancakes with honey before school.",
     "What does Anna eat in the morning?", "pancakes"),
    ("Jack lives in Pebble Bay with his mom. His best friend is a girl named Rosa.",
     "Who is Jack's best friend?", "Rosa"),
    ("Leo has a pet turtle. The turtle's name is Speedy. Speedy likes to eat lettuce.",
     "What is the name of Leo's pet?", "Speedy"),
    ("Leo has a pet turtle. The turtle's name is Speedy. Speedy likes to eat lettuce.",
     "What does Speedy like to eat?", "lettuce"),
    ("Zoe walked to the library because her bike was broken.",
     "Why did Zoe walk to the library?", "broken"),
    ("Sam and his sister Kate baked a chocolate cake for their mom's birthday.",
     "What kind of cake did Sam and Kate bake?", "chocolate"),
    ("Sam and his sister Kate baked a chocolate cake for their mom's birthday.",
     "Who is Sam's sister?", "Kate"),
    ("The little dog Max was scared of the thunder, so he hid under the bed.",
     "Where did Max hide?", "bed"),
]


def main():
    parser = argparse.ArgumentParser(description="RAG answering audit")
    parser.add_argument("--checkpoint", default="checkpoints/rag_sft_quick/best_model.pt")
    parser.add_argument("--data", default="output/rag")
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--people", type=int, default=40)
    parser.add_argument("--out", default="runs/rag_audit")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    def path(p):
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    import torch
    from scripts.eval_rag import answer
    from src.rag.load import load_model
    from src.tokenizer.loading import load_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(str(path(args.checkpoint)), device)
    model.eval()
    tok = load_tokenizer(str(path(args.tokenizer)))
    max_len = model.config.max_seq_len

    chunks = chunk_text(path(Path(args.data) / "corpus.txt").read_text(encoding="utf-8"), max_words=80)
    people = [parse_card(c) for c in chunks]
    test_ids = sorted({json.loads(x)["chunk"] for x in open(path(Path(args.data) / "test.jsonl"), encoding="utf-8")})
    rng = random.Random(args.seed)
    probe = rng.sample(test_ids, min(args.people, len(test_ids)))

    def ask(passage, question):
        return answer(model, tok, build_rag_prompt(question, [passage], tok, max_len), device)

    report = {"checkpoint": args.checkpoint}
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    say(f"Right card only, {len(probe)} test people. Score = true answer inside the model's answer.")
    for name, templates in [("Q1a trained question wording", TRAINED_QUESTIONS),
                            ("Q1b same facts, other question words", OTHER_QUESTIONS)]:
        right, by_key, examples = 0, {k: 0 for k in KEYS}, []
        for i in probe:
            p = people[i]
            for k in KEYS:
                q = templates[k].format(n=p["name"])
                got = ask(chunks[i], q)
                ok = p[k].lower() in got.lower()
                right += ok
                by_key[k] += ok
                if not ok and len(examples) < 8:
                    examples.append({"question": q, "truth": p[k], "model": got})
        n = len(probe) * 6
        report[name] = {"right": round(right / n, 3), "by_kind": {k: round(v / len(probe), 3) for k, v in by_key.items()},
                        "wrong_examples": examples}
        say(f"{name:<40} {right / n:6.1%}   " + "  ".join(f"{k} {v / len(probe):.0%}" for k, v in by_key.items()))

    say("")
    say("Q2 story-style passages written by hand (answer must be read, not copied from a known pattern):")
    right, rows = 0, []
    for passage, q, gold in STORIES:
        got = ask(passage, q)
        ok = gold.lower() in got.lower()
        right += ok
        rows.append({"passage": passage, "question": q, "truth": gold, "model": got, "right": ok})
        say(f"  {'RIGHT' if ok else 'wrong'}  {q:<42} truth: {gold:<10} model: {got}")
    report["Q2 stories"] = {"right": f"{right}/{len(STORIES)}", "rows": rows}
    say(f"Q2 total: {right}/{len(STORIES)}")

    out = path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "answering_" + Path(args.checkpoint).parent.name
    if (out / f"{stem}.json").exists():                 # KEEP OLD RUNS: an earlier result gets a new name
        stem += "_" + time.strftime("%Y%m%d_%H%M%S")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved {out / (stem + '.json')} and .txt")


if __name__ == "__main__":
    main()
