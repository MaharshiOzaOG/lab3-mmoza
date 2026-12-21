"""RAG checks (no GPU, no model): BM25 by hand, retrieval recall, prompt fits in 512 tokens.
Run from the project folder:  .venv\\Scripts\\python.exe runs\\rag_checks\\check_rag.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rag import BM25, build_rag_prompt, chunk_text  # noqa: E402
from src.tokenizer.loading import load_tokenizer  # noqa: E402

# 1) BM25 by hand: 3 tiny docs, query "crown"
docs = ["the crown the crown the crown", "a crown of gold", "a cup of wine"]
bm = BM25(docs)
idf = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)            # "crown" is in 2 of 3 docs
print(f"idf(crown) = {idf:.4f}  scores: {[round(bm.score('crown', i), 4) for i in range(3)]}")
assert abs(bm.idf["crown"] - idf) < 1e-9 and bm.score("crown", 2) == 0
assert bm.score("crown", 1) < bm.score("crown", 0) < 3 * bm.score("crown", 1)   # tf saturates

# 2) chunking: short paragraphs are joined, a long one is cut
chunks = chunk_text("a b c\n\nd e\n\n" + " ".join(["w"] * 12), max_words=5)
print("chunks:", chunks)
assert chunks == ["a b c\n\nd e", "w w w w w", "w w w w w", "w w"]

# 3) retrieval quality on the held-out test questions
chunks = chunk_text(Path("output/rag/corpus.txt").read_text(encoding="utf-8"), max_words=80)
bm = BM25(chunks)
qs = [json.loads(line) for line in open("output/rag/test.jsonl", encoding="utf-8")]
hit1 = hit3 = 0
for q in qs:
    top = [i for i, _ in bm.top_k(q["question"], 3)]
    hit1 += top[0] == q["chunk"]
    hit3 += q["chunk"] in top
print(f"{len(chunks)} chunks  {len(qs)} questions  recall@1 {hit1 / len(qs):.3f}  recall@3 {hit3 / len(qs):.3f}")
assert hit3 / len(qs) > 0.9

# 4) the prompt always fits: 1 BOS + prompt + 16 answer tokens <= 512, even with a too-long passage
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
passages = [chunks[i] for i, _ in bm.top_k(qs[0]["question"], 3)]
p = build_rag_prompt(qs[0]["question"], passages, tok, max_seq_len=512, max_new_tokens=16)
n = len(tok.encode(p, add_special_tokens=False))
print(f"normal prompt: {n} tokens\n{p}")
long_p = build_rag_prompt(qs[0]["question"], [" ".join(["story"] * 2000)] + passages, tok, max_seq_len=512, max_new_tokens=16)
n_long = len(tok.encode(long_p, add_special_tokens=False))
print(f"too-long passage -> prompt cut to {n_long} tokens")
assert n <= 512 - 16 - 1 and n_long <= 512 - 16 - 1
print("PASS")
