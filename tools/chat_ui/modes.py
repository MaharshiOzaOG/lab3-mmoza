"""CHAT PAGE: the kinds of prompt you can pick ("Prompt type" on the page).

THIS IS THE FILE TO CHANGE when a new skill is trained. To add one:
  1. write a build function:  what was typed (a dict) -> the exact prompt text the model was trained on
  2. add one entry to MODES at the bottom. The page draws the input boxes from it.
Optional: a check in check_answer(), if the program can work out the right answer itself.
"""
import re

import torch  # noqa: F401  (the server sets it up first)

from src.rag import BM25, build_rag_prompt, chunk_text


# --------------------------------------------------------------- build functions
# build(typed, ctx) -> (prompt, notes). ctx has: root, tokenizer, max_seq_len, max_new_tokens.
# notes = lines shown above the answer (for example the passages that were found).
def number_lines(story):
    """Story -> "1. first sentence\\n2. second sentence". Lines that are already numbered stay as they are."""
    story = story.strip()
    lines = [s.strip() for s in story.splitlines() if s.strip()]
    if lines and all(re.match(r"(\[\d+\] )?\d+\. ", s) for s in lines):
        return "\n".join(lines)
    sentences = []
    for line in lines:
        sentences += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))


def build_plain(typed, ctx):
    return typed["text"], []


def build_story_question(typed, ctx):
    question = re.sub(r"^question:\s*", "", typed["question"].strip(), flags=re.IGNORECASE)
    story = number_lines(typed.get("story", ""))
    return (story + "\n" if story else "") + f"Question: {question}\n", []


_search = {}                                   # corpus file -> (chunks, BM25), built once


def build_rag(typed, ctx):
    question = typed["question"].strip()
    notes = []
    if typed.get("passages", "").strip():
        passages = [p.strip() for p in re.split(r"\n\s*\n", typed["passages"]) if p.strip()]
    else:                                      # nothing typed: search the knowledge base, like scripts\eval_rag.py
        path = ctx["root"] / "output" / "rag" / "corpus.txt"
        if path not in _search:
            chunks = chunk_text(path.read_text(encoding="utf-8"), max_words=80)
            _search[path] = (chunks, BM25(chunks))
        chunks, bm = _search[path]
        found = bm.top_k(question, 3)
        passages = [chunks[i] for i, _ in found]
        notes = [f"Found, score {score:.1f}: {chunks[i]}" for i, score in found] or ["The search found nothing."]
    prompt = build_rag_prompt(question, passages, ctx["tokenizer"], ctx["max_seq_len"], ctx["max_new_tokens"])
    return prompt, notes


def build_qwen(think):                         # QWEN: Qwen3's chat format, thinking on or off
    def build(typed, ctx):
        from src.qwen import QwenTokenizer
        return QwenTokenizer.chat_prompt(typed["question"], think=think), []
    return build


# --------------------------------------------------------------- checks
def check_answer(prompt, text):
    """{"right": bool, "truth": str, "said": str} if the program knows the right answer, else None."""
    question = prompt.rsplit("Question:", 1)
    if len(question) < 2 or re.match(r"\[\d+\] ", prompt):     # no question, or several questions in one prompt
        return None
    story, question = question
    truth = None
    m = re.fullmatch(r"\s*(\d+)\s*[x*]\s*(\d+)\s*=\s*\?\s*", question)
    if m:
        truth = int(m.group(1)) * int(m.group(2))
    m = re.search(r'\bword "([A-Za-z]+)"', question)
    if m and story.strip():
        truth = len(re.findall(rf"\b{m.group(1)}\b", story, flags=re.IGNORECASE))
    if truth is None:
        return None
    said = re.search(r"</think>\s*Answer:\s*(-?\d+)", text)
    said = said.group(1) if said else None
    return {"right": said is not None and int(said) == truth, "truth": str(truth), "said": said or "no answer"}


# --------------------------------------------------------------- the list the page shows
MODES = [
    {   # QWEN
        "id": "qwen_think",
        "name": "Qwen3 chat, thinking on",
        "help": "Only for the Qwen3-1.7B models. It thinks inside <think> ... </think>, then answers. "
                "Use Randomness 0.6 (Qwen's advice; 0 can make it repeat). Prompt + answer max 4096 tokens.",
        "fields": [{"id": "question", "label": "Question", "rows": 3, "required": True}],
        "example": {"question": "What is 17 * 23?"},
        "max_new_tokens": 3500,
        "first_line_only": False,
        "temperature": 0.6,                     # QWEN: Qwen's advice for thinking
        "build": build_qwen(True),
    },
    {   # QWEN
        "id": "qwen_nothink",
        "name": "Qwen3 chat, thinking off",
        "help": "Only for the Qwen3-1.7B models. Answers straight away, no thinking.",
        "fields": [{"id": "question", "label": "Question", "rows": 3, "required": True}],
        "example": {"question": "Write one sentence about the moon."},
        "max_new_tokens": 300,
        "first_line_only": False,
        "temperature": 0.7,                     # QWEN: Qwen's advice without thinking
        "build": build_qwen(False),
    },
    {
        "id": "plain",
        "name": "Plain text",
        "help": "Sent exactly as typed. The base model continues it as a story.",
        "fields": [{"id": "text", "label": "Text", "rows": 3, "required": True}],
        "example": {"text": "Once upon a time, there was a little dog named Max."},
        "max_new_tokens": 200,
        "first_line_only": False,
        "build": build_plain,
    },
    {
        "id": "question",
        "name": "Story + question",
        "help": "For the reasoning models. Sentences get numbered for you. "
                "Leave the story empty for multiplication: 3 x 38 = ?",
        "fields": [
            {"id": "story", "label": "Story", "rows": 4, "required": False},
            {"id": "question", "label": "Question", "rows": 1, "required": True},
        ],
        "example": {
            "story": "Tom had a red ball. He gave the ball to Sue. Sue liked the ball very much.",
            "question": 'How many times does the word "ball" appear?',
        },
        "max_new_tokens": 250,
        "first_line_only": False,
        "build": build_story_question,
    },
    {
        "id": "rag",
        "name": "Passages + question (RAG)",
        "help": "For the RAG model. Put an empty line between passages. "
                "Leave passages empty to search the knowledge base (output\\rag\\corpus.txt).",
        "fields": [
            {"id": "passages", "label": "Passages", "rows": 4, "required": False},
            {"id": "question", "label": "Question", "rows": 1, "required": True},
        ],
        "example": {"passages": "", "question": "What is the name of Sue Birch's pet?"},
        "max_new_tokens": 16,
        "first_line_only": True,               # eval_rag.py also keeps only the first line
        "build": build_rag,
    },
]
