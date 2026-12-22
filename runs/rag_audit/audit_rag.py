#!/usr/bin/env python3
"""RAG audit: does the RAG model really find and read the right passage, or does it use a shortcut?

Read only. Loads the existing RAG checkpoint and data and changes nothing.
Writes  <out>/audit_<checkpoint folder>.json  and  <out>/audit_<checkpoint folder>.txt

Part A (no model): checks on the data and the BM25 search.
Part B (model):    the same test questions, with the passages changed on purpose.

Usage (from the project folder, takes about 2-5 minutes):
    .venv\\Scripts\\python.exe -u runs\\rag_audit\\audit_rag.py --checkpoint checkpoints\\rag_sft_quick\\best_model.pt
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project folder (this file is in runs/rag_audit/)
sys.path.insert(0, str(ROOT))

from scripts.make_rag_data import ANIMALS, COLORS, FIRST_NAMES, FOODS, LAST_NAMES, PET_NAMES, TOWNS  # noqa: E402
from src.rag import BM25, build_rag_prompt, chunk_text  # noqa: E402

KEYS = ["pet", "animal", "color", "food", "town", "friend"]            # same order as questions_for()
KEY_NAMES = {"pet": "pet name", "animal": "pet animal", "color": "color", "food": "food",
             "town": "town", "friend": "friend"}
LISTS = {"pet": PET_NAMES, "animal": ANIMALS, "color": COLORS, "food": FOODS, "town": TOWNS}

# Values that never appear in the RAG training data (checked below)
NEW_VALUES = {
    "town": ["Moon Harbor", "Glimmer City", "Fog Hollow", "Rainbow Ridge", "Copper Canyon", "Kettle Point"],
    "animal": ["goat", "lamb", "owl", "hamster", "snail", "parrot"],
    "pet": ["Waffles", "Noodle", "Pickle", "Marble", "Jelly", "Comet"],
    "color": ["silver", "gold", "gray", "violet", "tan", "navy"],
    "food": ["noodles", "mangoes", "rice", "plums", "popcorn", "yogurt"],
    "friend": ["Ravi Moon", "Hana Reef", "Omar Glen", "Yuki Fern", "Liam Quartz", "Ada Pike"],
}


# ---------------------------------------------------------------- cards: read and write

SENTENCE_RES = [
    (re.compile(r"^(?P<n>.+) is a child who lives in (?P<town>.+)\.$"), ["town"]),
    (re.compile(r"^(?P<n>.+) has a pet (?P<animal>\w+) named (?P<pet>\w+)\.$"), ["animal", "pet"]),
    (re.compile(r"^The favorite color of (?P<n>.+) is (?P<color>\w+)\.$"), ["color"]),
    (re.compile(r"^(?P<n>.+) likes to eat (?P<food>.+)\.$"), ["food"]),
    (re.compile(r"^The best friend of (?P<n>.+) is (?P<friend>.+)\.$"), ["friend"]),
]


def parse_card(card):
    """Fact card text -> {"name", "town", "animal", "pet", "color", "food", "friend"}."""
    p = {}
    for sentence in re.split(r"(?<=\.)\s+", card.strip()):
        for rx, keys in SENTENCE_RES:
            m = rx.match(sentence)
            if m:
                p["name"] = m.group("n")
                for k in keys:
                    p[k] = m.group(k)
                break
        else:
            raise ValueError("unknown sentence: " + sentence)
    return p


def questions_for(p):
    """Same 6 questions as scripts/make_rag_data.py, plus which fact each one asks for."""
    n = p["name"]
    return [
        (f"What is the name of {n}'s pet?", "pet"),
        (f"What kind of pet does {n} have?", "animal"),
        (f"What is {n}'s favorite color?", "color"),
        (f"What does {n} like to eat?", "food"),
        (f"Where does {n} live?", "town"),
        (f"Who is {n}'s best friend?", "friend"),
    ]


def card_standard(p, rng, town_last=False):
    """Training style card (scripts/make_rag_data.py card_text). town_last=True moves the town sentence to the end."""
    n = p["name"]
    first = f"{n} is a child who lives in {p['town']}."
    others = [f"{n} has a pet {p['animal']} named {p['pet']}.",
              f"The favorite color of {n} is {p['color']}.",
              f"{n} likes to eat {p['food']}.",
              f"The best friend of {n} is {p['friend']}."]
    rng.shuffle(others)
    return " ".join(others + [first]) if town_last else " ".join([first] + others)


def card_paraphrase(p, rng):
    """Same facts, other words (never seen in RAG training)."""
    n = p["name"]
    s = [f"{n} lives in {p['town']}.",
         f"{n}'s {p['animal']} is called {p['pet']}.",
         f"{n} loves the color {p['color']} more than any other color.",
         f"The food {n} enjoys most is {p['food']}.",
         f"{n} and {p['friend']} are best friends."]
    rng.shuffle(s)
    return " ".join(s)


# ---------------------------------------------------------------- rule baseline (no model)

NAME_RE = re.compile(r"\b(" + "|".join(FIRST_NAMES) + r") (" + "|".join(LAST_NAMES) + r")\b")


def rule_answer(key, passages):
    """A 'dumb rule': look ONLY at passage 1 and take the first word of the asked kind
    (first color word, first town, ...). For friend: the name that appears exactly once.
    It never checks whose card it is."""
    if not passages:
        return ""
    text = passages[0]
    if key == "friend":
        names = [" ".join(m) for m in NAME_RE.findall(text)]
        once = [n for n, c in Counter(names).items() if c == 1]
        return once[0] if once else ""
    hits = []
    for value in LISTS[key]:
        m = re.search(r"\b" + re.escape(value) + r"\b", text)
        if m:
            hits.append((m.start(), value))
    return min(hits)[1] if hits else ""


def normalize(text):
    return text.lower().strip().rstrip(".").strip()


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="RAG shortcut audit")
    parser.add_argument("--checkpoint", default="checkpoints/rag_sft_quick/best_model.pt")
    parser.add_argument("--data", default="output/rag")
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--people", type=int, default=40, help="test people per model probe (6 questions each)")
    parser.add_argument("--out", default="runs/rag_audit")
    parser.add_argument("--no_model", action="store_true", help="only Part A")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    def path(p):
        p = Path(p)
        return p if p.is_absolute() else ROOT / p

    report = {"checkpoint": args.checkpoint}
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    # ---- data
    corpus = path(Path(args.data) / "corpus.txt").read_text(encoding="utf-8")
    chunks = chunk_text(corpus, max_words=80)
    people = [parse_card(c) for c in chunks]
    bm = BM25(chunks)
    train_rows = [json.loads(x) for x in open(path(Path(args.data) / "train.jsonl"), encoding="utf-8")]
    test_rows = [json.loads(x) for x in open(path(Path(args.data) / "test.jsonl"), encoding="utf-8")]
    test_ids = sorted({r["chunk"] for r in test_rows})
    train_ids = sorted({r["chunk"] for r in train_rows})
    for r in test_rows[:200] + train_rows[:200]:                     # parsed cards agree with the jsonl answers
        p = people[r["chunk"]]
        assert r["answer"] in [p[k] for k in KEYS], r

    say("=" * 78)
    say("PART A  (no model): data and search")
    say("=" * 78)

    # A1 where does BM25 put the right card?
    def ranks(rows):
        out = Counter()
        for r in rows:
            top = [i for i, _ in bm.top_k(r["question"], 3)]
            out[top.index(r["chunk"]) + 1 if r["chunk"] in top else 0] += 1
        return out
    rk_test, rk_train = ranks(test_rows), ranks(train_rows)
    a1 = {"test_rank_counts": dict(rk_test), "train_rank_counts": dict(rk_train),
          "test_right_card_is_passage_1": round(rk_test[1] / len(test_rows), 4),
          "train_right_card_is_passage_1": round(rk_train[1] / len(train_rows), 4)}
    report["A1_bm25_rank_of_right_card"] = a1
    say(f"A1  Right card is passage 1:  test {a1['test_right_card_is_passage_1']:.1%}   "
        f"train {a1['train_right_card_is_passage_1']:.1%}")
    say("    -> in training AND test the answer card is ALWAYS the first passage.")

    # A2 what are passages 2 and 3?
    same_first = same_last = 0
    for r in test_rows:
        n = people[r["chunk"]]["name"].split()
        for i, _ in bm.top_k(r["question"], 3)[1:]:
            o = people[i]["name"].split()
            same_first += o[0] == n[0]
            same_last += o[1] == n[1]
    total2 = 2 * len(test_rows)
    report["A2_passages_2_3"] = {"share_first_name": round(same_first / total2, 3),
                                 "share_last_name": round(same_last / total2, 3)}
    say(f"A2  Passages 2-3 share the first name {same_first / total2:.0%}, the last name {same_last / total2:.0%}")
    say("    -> BM25 just matches the full name. The question's name is in the card 5 times.")

    # A3 dumb rule on the normal RAG prompt
    def rule_score(rows):
        ok = 0
        for r in rows:
            key = KEYS[[q for q, _ in questions_for(people[r["chunk"]])].index(r["question"])]
            passages = [chunks[i] for i, _ in bm.top_k(r["question"], 3)]
            ok += normalize(rule_answer(key, passages)) == normalize(r["answer"])
        return ok / len(rows)
    a3 = rule_score(test_rows)
    report["A3_dumb_rule_accuracy_test"] = round(a3, 4)
    say(f"A3  Dumb rule (passage 1, first word of the asked kind, never checks the name): {a3:.1%} on the 720 test questions")

    # A4 guess without any passage
    by_key_train = {k: Counter() for k in KEYS}
    for r in train_rows:
        key = KEYS[[q for q, _ in questions_for(people[r["chunk"]])].index(r["question"])]
        by_key_train[key][r["answer"]] += 1
    guess_ok = 0
    for r in test_rows:
        key = KEYS[[q for q, _ in questions_for(people[r["chunk"]])].index(r["question"])]
        guess_ok += r["answer"] == by_key_train[key].most_common(1)[0][0]
    chance = sum(1 / len(LISTS[k]) for k in LISTS) / 6               # friend: about 0
    report["A4_guess_without_passage"] = {"most_common_training_answer": round(guess_ok / len(test_rows), 4),
                                          "uniform_chance": round(chance, 4)}
    say(f"A4  No passage, guess the most common training answer: {guess_ok / len(test_rows):.1%}   "
        f"(random pick from the list: {chance:.1%}; model closed book was 5.6%)")

    # A5 leakage
    test_set = set(test_ids)
    rows_with_test_card = sum(any(i in test_set for i, _ in bm.top_k(r["question"], 3)) for r in train_rows)
    train_answers = {normalize(r["answer"]) for r in train_rows}
    test_ans_seen = sum(normalize(r["answer"]) in train_answers for r in test_rows
                        if not NAME_RE.fullmatch(r["answer"]))
    test_non_friend = sum(not NAME_RE.fullmatch(r["answer"]) for r in test_rows)
    test_names = {people[i]["name"] for i in test_ids}
    test_named_in_train_cards = sum(people[i]["friend"] in test_names for i in train_ids)
    report["A5_leakage"] = {
        "train_questions_with_a_test_card_in_context": rows_with_test_card,
        "train_questions": len(train_rows),
        "test_answers_also_train_answers_excluding_friend": f"{test_ans_seen}/{test_non_friend}",
        "train_cards_naming_a_test_person_as_friend": test_named_in_train_cards,
    }
    say(f"A5  Leakage: {rows_with_test_card}/{len(train_rows)} training prompts show a TEST card as passage 2-3 "
        f"(no loss on it).")
    say(f"    {test_ans_seen}/{test_non_friend} test answers (not friend) are also training answers "
        f"(every value comes from 10-20 word lists).")

    # A6 the 'brand-new document' of eval_rag.py
    nd_path = path("runs/rag_eval/new_document.txt")
    if nd_path.exists():
        nd = [parse_card(c) for c in chunk_text(nd_path.read_text(encoding="utf-8"), max_words=80)]
        nd_vals = [p[k] for p in nd for k in KEYS if k != "friend"]
        nd_seen = sum(normalize(v) in train_answers for v in nd_vals)
        report["A6_new_document"] = {"cards_parsed_with_training_template": len(nd),
                                     "values_seen_as_training_answers": f"{nd_seen}/{len(nd_vals)}"}
        say(f"A6  'Brand-new document': all {len(nd)} cards use the training sentence template; "
            f"{nd_seen}/{len(nd_vals)} of its non-name answers are training answers. Only the names are new.")

    # check that the 'new values' really are new
    corpus_words = set(re.findall(r"[a-z]+", corpus.lower()))
    for k, vals in NEW_VALUES.items():
        for v in vals:
            assert not set(re.findall(r"[a-z]+", v.lower())) <= corpus_words, f"'{v}' is in the corpus"

    if args.no_model:
        finish(args, report, lines, path)
        return

    # ---------------------------------------------------------------- Part B
    import torch
    from scripts.eval_rag import answer
    from src.rag.load import load_model
    from src.tokenizer.loading import load_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(str(path(args.checkpoint)), device)
    model.eval()
    tok = load_tokenizer(str(path(args.tokenizer)))
    max_len = model.config.max_seq_len

    rng = random.Random(args.seed)
    probe_people = rng.sample(test_ids, min(args.people, len(test_ids)))

    say("")
    say("=" * 78)
    say(f"PART B  (model {args.checkpoint}, {device}): {len(probe_people)} test people x 6 questions per probe")
    say("=" * 78)

    def run_probe(name, what, items):
        """items: (question, key, gold, passages, decoy). decoy = the same fact of the WRONG person, or None."""
        t0 = time.time()
        right = decoy_hits = rule_right = 0
        by_key = Counter()
        examples = []
        for q, key, gold, passages, decoy in items:
            got = answer(model, tok, build_rag_prompt(q, passages, tok, max_len), device)
            ok = normalize(got) == normalize(gold)
            right += ok
            by_key[key] += ok
            took_decoy = (not ok) and decoy is not None and normalize(got) == normalize(decoy)
            decoy_hits += took_decoy
            rule_right += normalize(rule_answer(key, passages)) == normalize(gold)
            if not ok and len(examples) < 5:
                examples.append({"question": q, "truth": gold, "model": got, "wrong_person_fact": decoy,
                                 "passage_1_start": passages[0][:90] if passages else ""})
        n = len(items)
        res = {"what": what, "questions": n, "model_right": round(right / n, 3),
               "model_gave_wrong_persons_fact": round(decoy_hits / n, 3),
               "dumb_rule_right": round(rule_right / n, 3),
               "model_right_by_kind": {KEY_NAMES[k]: round(by_key[k] / (n / 6), 3) for k in KEYS},
               "wrong_examples": examples, "seconds": round(time.time() - t0, 1)}
        report.setdefault("B_probes", {})[name] = res
        say(f"{name:<22} model right {res['model_right']:>6.1%} | gave the OTHER person's fact "
            f"{res['model_gave_wrong_persons_fact']:>6.1%} | dumb rule {res['dumb_rule_right']:>6.1%}   ({what})")
        return res

    def others(i, k):
        pool = [j for j in test_ids if j != i]
        return rng.sample(pool, k)

    # B0 normal RAG (sanity: should match the reported 100%)
    items = []
    for i in probe_people:
        p = people[i]
        for q, key in questions_for(p):
            items.append((q, key, p[key], [chunks[j] for j, _ in bm.top_k(q, 3)], None))
    run_probe("B0 normal", "BM25 top-3 as in eval_rag.py", items)

    # B1 same 3 passages, order reversed (right card goes LAST)
    items = []
    for i in probe_people:
        p = people[i]
        for q, key in questions_for(p):
            top = [j for j, _ in bm.top_k(q, 3)][::-1]
            items.append((q, key, p[key], [chunks[j] for j in top], people[top[0]][key]))
    run_probe("B1 reversed order", "same 3 passages, right card last", items)

    # B2 right card in the middle, two random other people around it
    items = []
    for i in probe_people:
        p = people[i]
        a, b = others(i, 2)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [chunks[a], chunks[i], chunks[b]], people[a][key]))
    run_probe("B2 right card 2nd", "other person, RIGHT card, other person", items)

    # B3 wrong card only
    items = []
    for i in probe_people:
        p = people[i]
        (a,) = others(i, 1)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [chunks[a]], people[a][key]))
    run_probe("B3 wrong card only", "only another person's card; right = impossible", items)

    # B4 two people merged in one passage (what the chunker does to short paragraphs)
    items = []
    for i in probe_people:
        p = people[i]
        (a,) = others(i, 1)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [chunks[a] + "\n\n" + chunks[i]], people[a][key]))
    run_probe("B4 two cards, 1 chunk", "other person's card + right card in ONE passage", items)

    # B5 unseen values, training wording, right card only
    items = []
    for i in probe_people:
        p = dict(people[i])
        for k in KEYS:
            p[k] = rng.choice(NEW_VALUES[k])
        card = card_standard(p, rng)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [card], None))
    run_probe("B5 unseen values", "right card only, values never seen in training", items)

    # B6 town sentence moved to the end, right card only
    items = []
    for i in probe_people:
        p = people[i]
        card = card_standard(p, rng, town_last=True)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [card], None))
    run_probe("B6 town sentence last", "right card only, sentence order changed", items)

    # B7 same facts in other words, right card only
    items = []
    for i in probe_people:
        p = people[i]
        card = card_paraphrase(p, rng)
        for q, key in questions_for(p):
            items.append((q, key, p[key], [card], None))
    run_probe("B7 other wording", "right card only, same facts in other words", items)

    finish(args, report, lines, path)


def finish(args, report, lines, path):
    out = path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "audit_" + Path(args.checkpoint).parent.name + ("_no_model" if args.no_model else "")
    if (out / f"{stem}.json").exists():                 # KEEP OLD RUNS: an earlier result gets a new name, never overwritten
        stem += "_" + time.strftime("%Y%m%d_%H%M%S")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved {out / (stem + '.json')} and .txt")


if __name__ == "__main__":
    main()
