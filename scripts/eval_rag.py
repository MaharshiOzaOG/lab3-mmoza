#!/usr/bin/env python3
"""Test RAG on the held-out people (never seen in training).

Three ways to ask each question (greedy decoding, answer = text before EOS / new line):
  closed_book : no context, just the question       -> the model can only guess
  rag         : BM25 top-3 passages + question      -> the real RAG pipeline
  oracle      : only the right card + question      -> best case if retrieval were perfect
Score = exact match (lowercase, no final period).

Usage:
    .venv\\Scripts\\python.exe scripts\\eval_rag.py --checkpoint checkpoints\\rag_sft_quick\\best_model.pt
    .venv\\Scripts\\python.exe scripts\\eval_rag.py --checkpoint checkpoints\\rag_sft_quick\\best_model.pt --ask "Where does Sue Birch live?"
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag import BM25, build_rag_prompt, chunk_text  # noqa: E402
from src.rag.load import load_model  # noqa: E402
from src.tokenizer.loading import load_tokenizer  # noqa: E402


def answer(model, tok, prompt, device, max_new_tokens=16):
    """prompt text -> tokenizer.encode -> greedy generate -> answer text."""
    ids = [tok.bos_token_id] + tok.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([ids], device=device)                       # (1, prompt_len)
    out = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    new_ids = out[0, len(ids):].tolist()                                 # only the generated part
    if tok.eos_token_id in new_ids:
        new_ids = new_ids[:new_ids.index(tok.eos_token_id)]
    return tok.decode(new_ids).split("\n")[0].strip()


def normalize(text):
    return text.lower().strip().rstrip(".").strip()


def question_type(q):
    for key, name in [("name of", "pet name"), ("kind of pet", "pet animal"), ("color", "color"),
                      ("eat", "food"), ("live", "town"), ("friend", "friend")]:
        if key in q:
            return name
    return "other"


def new_document_test(model, tok, device, max_seq_len):
    """A brand-new document, written right now: 40 people with names that are NOT in the training lists.
    Only this document is searched (the old knowledge base is not used)."""
    from scripts.make_rag_data import card_text, make_person, questions_for
    rng = random.Random(123)
    names = [f"{first} {last}" for first in ["Zara", "Hugo", "Iris", "Felix", "Nora", "Oscar", "Wren", "Milo"]
             for last in ["Quill", "Thorn", "Plum", "Copper", "Fern"]]
    people = [make_person(n, names, rng) for n in names]
    doc = "\n\n".join(card_text(p, rng) for p in people)
    Path("runs/rag_eval").mkdir(parents=True, exist_ok=True)
    nd_file = Path("runs/rag_eval/new_document.txt")
    if not nd_file.exists():                                  # KEEP OLD RUNS: never overwrite an earlier file
        nd_file.write_text(doc, encoding="utf-8")              # so you can read it

    print(f"  new document test: {len(people)} new people, {len(people) * 6} questions ...", flush=True)
    chunks = chunk_text(doc, max_words=80)
    bm = BM25(chunks)
    right_rag = right_closed = total = 0
    examples = []
    for p in people:
        for question, gold in questions_for(p):
            passages = [chunks[i] for i, _ in bm.top_k(question, 3)]
            got_rag = answer(model, tok, build_rag_prompt(question, passages, tok, max_seq_len), device)
            got_closed = answer(model, tok, build_rag_prompt(question, [], tok, max_seq_len), device)
            right_rag += normalize(got_rag) == normalize(gold)
            right_closed += normalize(got_closed) == normalize(gold)
            total += 1
            if len(examples) < 6:
                examples.append({"question": question, "answer": gold, "rag": got_rag, "closed_book": got_closed})
    return {"questions": total, "rag_accuracy": round(right_rag / total, 3),
            "closed_book_accuracy": round(right_closed / total, 3), "examples": examples}


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="output/rag")
    parser.add_argument("--tokenizer", default="assets/tokenizers/english_bytebpe_8k.json")
    parser.add_argument("--n", type=int, default=300, help="test questions to use (0 = all 720)")
    parser.add_argument("--ask", default="", help="ask one question, show retrieved passages and the answer")
    parser.add_argument("--doc", default="", help="with --ask: search THIS text file instead of the knowledge base")
    parser.add_argument("--out", default="", help="save results json here (default runs/rag_eval/<checkpoint folder>.json)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    model.eval()
    max_seq_len = model.config.max_seq_len
    tok = load_tokenizer(args.tokenizer)
    doc_path = Path(args.doc) if args.doc else Path(args.data, "corpus.txt")
    chunks = chunk_text(doc_path.read_text(encoding="utf-8"), max_words=80)
    bm = BM25(chunks)

    if args.ask:                                                         # one question, show every step
        top = bm.top_k(args.ask, 3)
        for rank, (i, score) in enumerate(top, 1):
            print(f"[{rank}] chunk {i}  BM25 {score:.2f}\n    {chunks[i]}")
        prompt = build_rag_prompt(args.ask, [chunks[i] for i, _ in top], tok, max_seq_len)
        print(f"\nRAG answer:         {answer(model, tok, prompt, device)}")
        print(f"closed-book answer: {answer(model, tok, build_rag_prompt(args.ask, [], tok, max_seq_len), device)}")
        return

    rows = [json.loads(line) for line in open(Path(args.data, "test.jsonl"), encoding="utf-8")]
    if args.n:
        rows = rows[:args.n]

    correct = defaultdict(int)                     # mode -> number right
    by_type = defaultdict(lambda: defaultdict(int))
    examples = []
    hit3 = 0
    for step, r in enumerate(rows, 1):
        top = [i for i, _ in bm.top_k(r["question"], 3)]
        hit3 += r["chunk"] in top
        contexts = {
            "closed_book": [],
            "rag": [chunks[i] for i in top],
            "oracle": [chunks[r["chunk"]]],
        }
        got = {}
        for mode, passages in contexts.items():
            prompt = build_rag_prompt(r["question"], passages, tok, max_seq_len)
            got[mode] = answer(model, tok, prompt, device)
            ok = normalize(got[mode]) == normalize(r["answer"])
            correct[mode] += ok
            by_type[question_type(r["question"])][mode] += ok
        if len(examples) < 12:
            examples.append({"question": r["question"], "answer": r["answer"], **got})
        if step % 50 == 0 or step == len(rows):
            print(f"  {step}/{len(rows)} questions   rag right so far {correct['rag']}/{step}", flush=True)

    n = len(rows)
    result = {
        "checkpoint": args.checkpoint,
        "questions": n,
        "retrieval_recall@3": round(hit3 / n, 3),
        "accuracy": {mode: round(c / n, 3) for mode, c in correct.items()},
        "rag_accuracy_by_type": {t: round(v["rag"] / max(1, sum(question_type(r["question"]) == t for r in rows)), 3)
                                 for t, v in by_type.items()},
        "examples": examples,
        "new_document_test": new_document_test(model, tok, device, max_seq_len),
    }
    print(json.dumps(result, indent=2))

    out = Path(args.out) if args.out else Path("runs/rag_eval") / f"{Path(args.checkpoint).parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():                                          # KEEP OLD RUNS: an earlier result gets a new name, never overwritten
        out = out.with_name(f"{out.stem}_{time.strftime('%Y%m%d_%H%M%S')}{out.suffix}")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
