"""Write the RAG prompt text, and make sure it fits in the model's context window.

The prompt looks like this (the model writes the answer after "Answer:"):

    Context:
    <passage 1>

    <passage 2>

    <passage 3>

    Question: What is the name of Lily Oak's pet?
    Answer:
"""

from typing import List


def format_rag_prompt(question: str, passages: List[str]) -> str:
    """Passages + question -> prompt text. No passages = closed-book prompt (just the question)."""
    if not passages:
        return f"Question: {question}\nAnswer:"
    context = "\n\n".join(passages)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def build_rag_prompt(question: str, passages: List[str], tokenizer,
                     max_seq_len: int = 512, max_new_tokens: int = 16) -> str:
    """Like format_rag_prompt, but keeps  1 (BOS) + prompt tokens + max_new_tokens  <= max_seq_len.

    If it is too long:
    1. drop the LAST passage (the worst match), again and again
    2. if one passage alone is still too long, cut words off its end
    """
    budget = max_seq_len - max_new_tokens - 1           # -1 for the BOS token put in front by tokenizer.encode

    def n_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    passages = list(passages)
    while len(passages) > 1 and n_tokens(format_rag_prompt(question, passages)) > budget:
        passages.pop()                                   # step 1

    prompt = format_rag_prompt(question, passages)
    while passages and n_tokens(prompt) > budget:        # step 2
        words = passages[0].split()
        if len(words) <= 10:                             # nothing left to cut: give up on the context
            passages = []
        else:
            passages[0] = " ".join(words[:-10])          # cut 10 words at a time
        prompt = format_rag_prompt(question, passages)
    return prompt
