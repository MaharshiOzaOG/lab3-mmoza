#!/usr/bin/env python3
"""Shortcut checks for RAG data v2 (no model). A model trained on this data must beat every rule here by a lot.

Rules (all of them read only the passages and the question, never the answer):
  R1 guess from the question      most common training answer for that kind of question
  R2 always "not in the text"
  R3 first passage                first word of the asked kind in passage 1 (the v1 shortcut)
  R4 any passage                  first word of the asked kind in any passage
  R5 name + first word            the first passage that has the person's full name, its first word of the asked
                                  kind; "not in the text" if no passage has the name or no such word
  R6 name + last word             the same, last word of the asked kind
Plus: leakage between splits, right-passage position, lengths, BM25 search on the test knowledge base.

Usage:  .venv\\Scripts\\python.exe scripts\\check_rag_data_v2.py output\\rag_v2
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_rag_data_v2 import (NOT_IN_TEXT, QUESTIONS, TEST_FIRST, TEST_LAST, TRAIN_FIRST, TRAIN_LAST,  # noqa: E402
                              VALUES)

ALL_FIRST = TRAIN_FIRST + TEST_FIRST
FULL_NAME_RE = re.compile(r"\b(" + "|".join(ALL_FIRST) + r") (" + "|".join(TRAIN_LAST + TEST_LAST) + r")\b")


def load(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def words_of_kind(kind, text, asked_name):
    """Every word of this kind in the text, in order: [(position, word)]."""
    hits = []
    if kind == "friend":
        for m in FULL_NAME_RE.finditer(text):
            if m.group(0) != asked_name:
                hits.append((m.start(), m.group(0)))
        return hits
    if kind == "sibling":
        asked_first = asked_name.split()[0]
        for f in ALL_FIRST:
            for m in re.finditer(r"\b" + f + r"\b(?! (" + "|".join(TRAIN_LAST + TEST_LAST) + r")\b)", text):
                if f != asked_first:
                    hits.append((m.start(), f))
        return sorted(hits)
    for v in VALUES[kind][0] + VALUES[kind][1]:
        flags = 0 if kind == "pet" else re.IGNORECASE
        for m in re.finditer(r"\b" + re.escape(v) + r"\b", text, flags):
            hits.append((m.start(), v))
    return sorted(hits)


def asked_name(row):
    m = FULL_NAME_RE.search(row["question"])
    return m.group(0)


def norm(s):
    return s.lower().strip()


def run_checks(folder):
    folder = Path(folder)
    lines = ["SHORTCUT CHECKS (scripts\\check_rag_data_v2.py, no model)", "-" * 70]
    splits = [s for s in ("train", "dev", "test") if (folder / f"{s}.jsonl").exists()]
    data = {s: load(folder / f"{s}.jsonl") for s in splits}
    passages = {s: {p["id"]: p for p in load(folder / f"passages_{s}.jsonl")} for s in splits}
    people = {s: load(folder / f"people_{s}.jsonl") for s in splits}

    # R1 needs the most common TRAINING answer per kind
    common = {}
    if "train" in data:
        by_kind = defaultdict(Counter)
        for r in data["train"]:
            by_kind[r["kind"]][r["answer"]] += 1
        common = {k: c.most_common(1)[0][0] for k, c in by_kind.items()}

    header = f"{'split':<6}{'R1 guess':>10}{'R2 not-in':>11}{'R3 1st psg':>12}{'R4 any psg':>12}{'R5 name+1st':>13}{'R6 name+last':>14}"
    lines.append(header)
    best_rule = {}
    for s in splits:
        rows = data[s]
        score = Counter()
        for r in rows:
            name = asked_name(r)
            texts = [passages[s][i]["text"] for i in r["passage_ids"]]
            gold = norm(r["answer"])
            score["R1"] += norm(common.get(r["kind"], NOT_IN_TEXT)) == gold
            score["R2"] += gold == NOT_IN_TEXT
            h = words_of_kind(r["kind"], texts[0], name)
            score["R3"] += norm(h[0][1] if h else NOT_IN_TEXT) == gold
            h_any = [w for t in texts for w in words_of_kind(r["kind"], t, name)]
            score["R4"] += norm(h_any[0][1] if h_any else NOT_IN_TEXT) == gold
            with_name = [t for t in texts if name in t]
            h5 = words_of_kind(r["kind"], with_name[0], name) if with_name else []
            score["R5"] += norm(h5[0][1] if h5 else NOT_IN_TEXT) == gold
            score["R6"] += norm(h5[-1][1] if h5 else NOT_IN_TEXT) == gold
        n = len(rows)
        pct = {k: score[k] / n for k in ("R1", "R2", "R3", "R4", "R5", "R6")}
        best_rule[s] = max(pct.items(), key=lambda kv: kv[1])
        lines.append(f"{s:<6}" + "".join(f"{pct[k]:>{w}.1%}" for k, w in
                                         [("R1", 10), ("R2", 11), ("R3", 12), ("R4", 12), ("R5", 13), ("R6", 14)]))
    if common:
        real = defaultdict(Counter)
        for r in data["train"]:
            if r["answer"] != NOT_IN_TEXT:
                real[r["kind"]][r["answer"]] += 1
        lines.append("R1 above is just 'not in the text'. Guessing the most common REAL answer per kind instead: " +
                     ", ".join(f"{s} {sum(r['answer'] == real[r['kind']].most_common(1)[0][0] for r in data[s]) / len(data[s]):.1%}"
                               for s in splits))
    lines.append("Best dumb rule per split: " + ", ".join(f"{s} {k} {v:.1%}" for s, (k, v) in best_rule.items()))
    lines.append("A model only shows real reading if it beats the best rule by a wide margin on dev AND test.")
    lines.append("")

    # leakage and balance
    if "train" in data and "test" in data:
        tr_names = {p["name"] for p in people["train"]}
        te_names = {p["name"] for p in people["test"]}
        tr_first = {n.split()[0] for n in tr_names}
        tr_last = {n.split()[1] for n in tr_names}
        lines.append(f"Test people sharing a full name with train: {len(te_names & tr_names)}; "
                     f"sharing a first name: {sum(n.split()[0] in tr_first for n in te_names)}; "
                     f"a last name: {sum(n.split()[1] in tr_last for n in te_names)}")
        tr_forms = {r["q_form"] for r in data["train"]}
        te_q = {r["question"] for r in data["test"]}
        same_wording = sum(any(f.format(N="", R="").strip() == q.replace(asked_name({"question": q}), "").strip()
                               for k in QUESTIONS for f in QUESTIONS[k][0]) for q in te_q)
        lines.append(f"Test questions written with a training wording: {same_wording} of {len(te_q)}")
        tr_text = {p["text"] for p in passages["train"].values()}
        lines.append(f"Test passages identical to a train passage: "
                     f"{sum(p['text'] in tr_text for p in passages['test'].values())}")
        lines.append(f"Training question forms used: {len(tr_forms)}")
    if "dev" in data and "train" in data:
        dv = {p["name"] for p in people["dev"]}
        lines.append(f"Dev people also in train: {len(dv & {p['name'] for p in people['train']})}")
    for s in splits:
        rows = data[s]
        pos = Counter(r["gold"] for r in rows)
        kinds = Counter(r["kind"] for r in rows)
        lines.append(f"{s}: right passage position {dict(sorted(pos.items()))}  "
                     f"kinds min {min(kinds.values())} max {max(kinds.values())}  "
                     f"answer 'not in the text' {sum(r['answer'] == NOT_IN_TEXT for r in rows) / len(rows):.1%}")

    # the data is right: answers are in the right passage, "person missing" really has no passage about the person
    for s in splits:
        ok = bad_missing = n_ans = 0
        for r in data[s]:
            if r["case"] == "answer":
                n_ans += 1
                ok += r["answer"].lower() in passages[s][r["passage_ids"][r["gold"]]]["text"].lower()
            if r["case"] == "person_missing":
                bad_missing += any(passages[s][i]["person"] == asked_name(r) for i in r["passage_ids"])
        lines.append(f"{s}: answer found in the right passage (capitals ignored) {ok}/{n_ans}; 'person missing' rows with a passage "
                     f"about that person: {bad_missing}")

    # BM25 search on the test knowledge base (for later RAG tests with search)
    try:
        from src.rag import BM25
        s = "test" if "test" in data else splits[-1]
        plist = [passages[s][i] for i in sorted(passages[s])]
        bm = BM25([p["text"] for p in plist])
        answerable = [r for r in data[s] if r["gold"] >= 0][:600]
        hit1 = hit3 = 0
        for r in answerable:
            name = asked_name(r)
            top = [plist[i]["person"] for i, _ in bm.top_k(r["question"], 3)]
            hit1 += top[:1] == [name]
            hit3 += name in top
        lines.append(f"BM25 on the {s} knowledge base ({len(plist)} passages): a passage about the asked person is "
                     f"top-1 for {hit1 / len(answerable):.1%}, in top-3 for {hit3 / len(answerable):.1%} "
                     f"({len(answerable)} questions)")
    except Exception as e:  # noqa: BLE001
        lines.append(f"BM25 check skipped: {e}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "output/rag_v2"
    text = run_checks(folder)
    print(text)
    out = Path(folder) / "CHECKS.txt"
    if out.exists():                                                   # KEEP OLD RUNS
        import time
        out = out.with_name(f"CHECKS_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    out.write_text(text + "\n", encoding="utf-8")
    print(f"saved {out}")
