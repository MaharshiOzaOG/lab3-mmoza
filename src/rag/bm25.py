"""BM25: the classic word-match search score (no neural network).

For a query word w and a chunk d:
    idf(w)      = log( (N - n_w + 0.5) / (n_w + 0.5) + 1 )      N = number of chunks, n_w = chunks that contain w
    part(w, d)  = idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
    score(q, d) = sum of part(w, d) over the query words
Rare words (a name) get a big idf, common words ("the", "is") almost zero.
tf = how many times w is in d. The tf part saturates: 3 times is worth more than 1 time, but much less than 3x.
"""

import math
import re
from collections import Counter
from typing import List, Tuple


def words_of(text: str) -> List[str]:
    """Lowercase words and numbers: "Lily Oak's pet?" -> ["lily", "oak", "s", "pet"]."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, chunks: List[str], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self.counts = [Counter(words_of(c)) for c in chunks]   # one word -> count table per chunk
        self.lengths = [sum(c.values()) for c in self.counts]  # words per chunk
        self.avg_len = sum(self.lengths) / len(chunks)

        n_chunks = len(chunks)
        chunks_with_word = Counter()                            # n_w: in how many chunks each word appears
        for c in self.counts:
            chunks_with_word.update(c.keys())
        self.idf = {
            w: math.log((n_chunks - n + 0.5) / (n + 0.5) + 1)
            for w, n in chunks_with_word.items()
        }

        self.chunks_by_word = {}                                # word -> list of chunk indexes that contain it
        for i, c in enumerate(self.counts):
            for w in c:
                self.chunks_by_word.setdefault(w, []).append(i)

    def score(self, query: str, i: int) -> float:
        """BM25 score of chunk i for this query."""
        counts = self.counts[i]
        length_ratio = self.lengths[i] / self.avg_len
        total = 0.0
        for w in words_of(query):
            tf = counts.get(w, 0)
            if tf == 0:
                continue
            total += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length_ratio))
        return total

    def top_k(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        """The k best chunks as (chunk index, score), best first.

        Only chunks that share at least one word with the query can score above 0, so only those are scored.
        """
        candidates = set()
        for w in words_of(query):
            candidates.update(self.chunks_by_word.get(w, []))
        scores = [(i, self.score(query, i)) for i in candidates]
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:k]
