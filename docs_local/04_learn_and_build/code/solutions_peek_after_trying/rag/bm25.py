"""src/rag/bm25.py -- keyword search, from scratch (no embeddings, no GPU)."""
import math, re
from collections import Counter

STOP = set("the a an and or of to in is it i you he she we they my thy thou me him her his that this "
           "with for be not but so as on at by what all your our are was will have do shall".split())

def tokenize(text):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]            # term counts per chunk
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.len) / len(docs)
        df = Counter(w for c in self.tf for w in c)                # how many chunks contain w
        N = len(docs)
        self.idf = {w: math.log((N - n + 0.5) / (n + 0.5) + 1) for w, n in df.items()}

    def score(self, query, i):
        tf, s = self.tf[i], 0.0
        norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)   # long chunks pay a penalty
        for w in tokenize(query):
            f = tf.get(w, 0)
            if f:
                s += self.idf[w] * f * (self.k1 + 1) / (f + norm)            # saturates: 10 hits != 10x
        return s

    def top_k(self, query, k=3):
        scores = [self.score(query, i) for i in range(len(self.docs))]
        best = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
        return [(i, scores[i]) for i in best]
