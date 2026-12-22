"""src/rag/prompt.py -- glue: retrieve, then fit passages into the 512-token window."""

def build_rag_prompt(question, bm25, tokenizer, max_seq_len=512, max_new_tokens=64, k=3):
    budget = max_seq_len - max_new_tokens                     # room left for the prompt
    tail = f"Question: {question}\n"
    used = len(tokenizer.encode(tail, add_special_tokens=False)) + 4
    passages = []
    for i, _ in bm25.top_k(question, k):
        n = len(tokenizer.encode(bm25.docs[i] + "\n", add_special_tokens=False))
        if used + n > budget:
            break                                             # best passage first, so we drop the worst
        passages.append(bm25.docs[i]); used += n
    return "Passage:\n" + "\n\n".join(passages) + "\n" + tail
