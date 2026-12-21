#!/usr/bin/env python3
"""scripts/make_rag_data.py -- 'Who says <line>?' : the answer is the speaker tag in the passage.
The question does NOT contain the passage, so the model can only answer if retrieval finds it."""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.rag.chunk import chunk_speeches

text = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "output/rag"); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
chunks = chunk_speeches(text)
cut = int(len(chunks) * 0.9)
for split, ids in [("train", range(cut)), ("test", range(cut, len(chunks)))]:
    with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for ci in ids:
            for sp in chunks[ci].split("\n\n"):
                head, *lines = sp.split("\n")
                lines = [l for l in lines if len(l.split()) >= 5]
                if re.fullmatch(r"[A-Z][A-Za-z .']+:", head) and lines:
                    f.write(json.dumps({"question": f'Who says "{rng.choice(lines)}"?',
                                        "answer": head[:-1], "chunk": ci}) + "\n")
print("chunks:", len(chunks), "->", out)
