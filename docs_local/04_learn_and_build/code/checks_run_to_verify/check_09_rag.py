import json, math, random
from pathlib import Path
from src.rag.bm25 import BM25
from src.rag.chunk import chunk_speeches
from src.rag.prompt import build_rag_prompt
from src.tokenizer.loading import load_tokenizer

# 1) BM25 by hand: 3 tiny docs, query "crown"
docs = ["the crown the crown the crown", "a crown of gold", "a cup of wine"]
bm = BM25(docs)
idf = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)          # "crown" is in 2 of 3 docs
print(f"idf(crown) = {idf:.4f}  scores: {[round(bm.score('crown', i), 4) for i in range(3)]}")
assert abs(bm.idf["crown"] - idf) < 1e-9 and bm.score("crown", 2) == 0
# 'crown' x3 in doc0 scores MORE than doc1, but far less than 3x: term frequency saturates
assert bm.score("crown", 1) < bm.score("crown", 0) < 3 * bm.score("crown", 1)

# 2) retrieval quality on held-out "Who says ...?" questions
chunks = chunk_speeches(Path("output/tinyshakespeare/input.txt").read_text(encoding="utf-8"))
bm = BM25(chunks)
qs = [json.loads(l) for l in open("output/rag/test.jsonl")]
qs = random.Random(0).sample(qs, 300)
hit1 = hit3 = 0
for q in qs:
    top = [i for i, _ in bm.top_k(q["question"], 3)]
    hit1 += top[0] == q["chunk"]; hit3 += q["chunk"] in top
print(f"{len(chunks)} chunks   recall@1 {hit1 / len(qs):.2f}   recall@3 {hit3 / len(qs):.2f}")
assert hit3 / len(qs) > 0.8

# 3) the prompt always fits the 512 window with room for the answer
tok = load_tokenizer("submission/tokenizer.json")
p = build_rag_prompt(qs[0]["question"], bm, tok, max_seq_len=512, max_new_tokens=64)
n = len(tok.encode(p, add_special_tokens=False))
print(f"prompt tokens {n} <= {512 - 64}\n" + p[-300:])
assert n <= 512 - 64
print("PASS")
