"""Cut a long text into small passages ("chunks") that retrieval can return one by one."""

from typing import List


def chunk_text(text: str, max_words: int = 80) -> List[str]:
    """Split text on blank lines into paragraphs, then pack paragraphs into chunks of at most max_words words.

    - Short paragraphs next to each other are joined into one chunk.
    - A paragraph longer than max_words is cut into pieces of max_words words.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = []          # paragraphs waiting to become one chunk
    current_words = 0

    for paragraph in paragraphs:
        words = paragraph.split()

        if len(words) > max_words:                          # too long: close the open chunk, then cut this one
            if current:
                chunks.append("\n\n".join(current))
                current, current_words = [], 0
            for start in range(0, len(words), max_words):
                chunks.append(" ".join(words[start:start + max_words]))
            continue

        if current_words + len(words) > max_words:          # would not fit: close the open chunk first
            chunks.append("\n\n".join(current))
            current, current_words = [], 0

        current.append(paragraph)
        current_words += len(words)

    if current:
        chunks.append("\n\n".join(current))
    return chunks
