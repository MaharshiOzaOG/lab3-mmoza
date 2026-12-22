"""RAG (retrieval-augmented generation): find passages that match a question and put them in the prompt.

Steps:
1. chunk.py   cut the knowledge text into small passages (chunks)
2. bm25.py    score every chunk against the question, keep the top 3
3. prompt.py  write  Context + Question + "Answer:"  so it fits in the model's 512 tokens
Then the prompt goes to tokenizer.encode() and model.generate() as usual.
"""

from .bm25 import BM25
from .chunk import chunk_text
from .prompt import build_rag_prompt, format_rag_prompt

__all__ = ["BM25", "chunk_text", "build_rag_prompt", "format_rag_prompt"]
