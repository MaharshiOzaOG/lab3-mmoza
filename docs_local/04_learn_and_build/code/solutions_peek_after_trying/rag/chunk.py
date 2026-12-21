"""src/rag/chunk.py -- cut the corpus into retrievable pieces."""

def chunk_speeches(text, max_words=120):
    """Shakespeare is already chunked by blank lines: one speech = 'SPEAKER:' + its lines.
    Pack whole speeches together until a chunk reaches ~max_words."""
    speeches = [s.strip() for s in text.split("\n\n") if s.strip()]
    chunks, cur = [], []
    for sp in speeches:
        if cur and sum(len(s.split()) for s in cur) + len(sp.split()) > max_words:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(sp)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks
