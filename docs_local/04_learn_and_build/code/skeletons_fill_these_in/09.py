# src/rag/bm25.py
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = ...        # TODO: Counter of tokens per doc
        self.len = ...       # TODO: doc lengths;  self.avgdl = mean length
        df = ...             # TODO: in how many docs does each word appear?
        self.idf = ...       # TODO: log((N - n + 0.5) / (n + 0.5) + 1)

    def score(self, query, i):
        ...                  # TODO: sum over query words of
                             #       idf * f*(k1+1) / (f + k1*(1 - b + b*len_i/avgdl))

    def top_k(self, query, k=3):
        ...                  # TODO: [(doc_index, score)] best first

# src/rag/prompt.py
def build_rag_prompt(question, bm25, tokenizer, max_seq_len=512, max_new_tokens=64, k=3):
    budget = ...             # TODO: tokens the prompt may use
    ...                      # TODO: add top passages while they fit
    return "Passage:\n" + ... + f"\nQuestion: {question}\n"   # same format as your reasoning data

# submission/standalone_inference.py line 114, just BEFORE tokenizer.encode(prompt, ...):
    if runtime.get("rag") is not None:
        prompt = build_rag_prompt(prompt, runtime["rag"], tokenizer, max_new_tokens=max_new_tokens)
