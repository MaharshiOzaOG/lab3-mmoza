"""QWEN CHECK: is MY code running Qwen3-1.7B correctly?  (CPU, float32, ~5-10 min, ~11 GB RAM at the peak)

Part 1  Reference: Hugging Face's own Qwen3 gives the next-token scores (logits) for 2 prompts.
Part 2  My code with all fixes: the scores must match the reference (tiny float differences only).
Part 3  Break-it test: my code with ONE fix removed at a time. The answers must go wrong:
          no_qk_norm, rope_10000, swap_up_gate, my_tokenizer (my 8k BPE numbers fed to Qwen)

Run:  .venv\\Scripts\\python.exe scripts\\qwen_check.py
Writes: runs\\qwen_check_<time>\\results.json, report.txt, RUN_LABEL.txt   (a new folder every run)
"""
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.qwen import DEFAULT_DIR, QwenTokenizer, load_my_qwen  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(max(1, (torch.get_num_threads())))
OUT = ROOT / "runs" / f"qwen_check_{datetime.now():%Y%m%d_%H%M%S}"
OUT.mkdir(parents=True)
TOK = QwenTokenizer()
PLAIN = "The capital of France is"
CHAT = TOK.chat_prompt("What is 12 + 7? Reply with just the number.", think=False)
N_NEW = 12
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


@torch.no_grad()
def scores(model_call, ids):
    return model_call(torch.tensor([ids]))  # (1, T, vocab)


@torch.no_grad()
def greedy(model, ids):
    logits, _, past = model(torch.tensor([ids]), past_kvs=None, use_cache=True)
    out = []
    for _ in range(N_NEW):
        nxt = int(logits[0, -1].argmax())
        if nxt in TOK.stop_ids:
            break
        out.append(nxt)
        logits, _, past = model(torch.tensor([[nxt]]), past_kvs=past, use_cache=True)
    return TOK.decode(out)


def top5(logits):
    p = torch.softmax(logits[0, -1].float(), -1)
    v, i = p.topk(5)
    return [[TOK.decode([j]), round(float(x), 4)] for j, x in zip(i.tolist(), v.tolist())]


plain_ids, chat_ids = TOK.encode(PLAIN), TOK.encode(CHAT)
results = {"plain_prompt": PLAIN, "chat_prompt": CHAT, "runs": {}}
t0 = time.time()

# ---------------------------------------------------------------- Part 1: reference (Hugging Face)
say("== Part 1: Hugging Face reference (float32, CPU)")
from transformers import AutoModelForCausalLM  # noqa: E402
hf = AutoModelForCausalLM.from_pretrained(str(DEFAULT_DIR), torch_dtype=torch.float32).eval()
ref_plain = scores(lambda x: hf(input_ids=x).logits, plain_ids)
ref_chat = scores(lambda x: hf(input_ids=x).logits, chat_ids)
with torch.no_grad():
    g = hf.generate(torch.tensor([chat_ids]), max_new_tokens=N_NEW, do_sample=False)
ref_answer = TOK.decode([t for t in g[0, len(chat_ids):].tolist() if t not in TOK.stop_ids])
results["reference"] = {"top5": top5(ref_plain), "chat_answer": ref_answer}
say(f"   '{PLAIN}' -> top 5: {top5(ref_plain)}")
say(f"   chat answer: {ref_answer!r}")
del hf
gc.collect()


# ---------------------------------------------------------------- Part 2 + 3: my code
def run(name, break_it=None, wrong_tokenizer=False):
    say(f"\n== My code: {name}")
    model = load_my_qwen(break_it=break_it)
    p_ids, c_ids = plain_ids, chat_ids
    if wrong_tokenizer:
        from src.tokenizer.loading import load_tokenizer
        mine = load_tokenizer(str(ROOT / "assets" / "tokenizers" / "english_bytebpe_8k.json"))
        p_ids, c_ids = mine.encode(PLAIN, add_special_tokens=False), mine.encode(CHAT, add_special_tokens=False)
        say(f"   my tokenizer gives {p_ids[:8]}..., Qwen's gives {plain_ids[:8]}...")
    lp = scores(lambda x: model(x)[0], p_ids)
    r = {"top5": top5(lp), "chat_answer": greedy(model, c_ids)}
    if not wrong_tokenizer:
        lc = scores(lambda x: model(x)[0], c_ids)
        r["max_logit_diff"] = round(max(float((lp - ref_plain).abs().max()), float((lc - ref_chat).abs().max())), 5)
        r["same_top1_every_position"] = bool((lp.argmax(-1) == ref_plain.argmax(-1)).all()
                                             and (lc.argmax(-1) == ref_chat.argmax(-1)).all())
    say(f"   '{PLAIN}' -> top 5: {r['top5']}")
    say(f"   chat answer: {r['chat_answer']!r}")
    if "max_logit_diff" in r:
        say(f"   biggest score difference vs reference: {r['max_logit_diff']}   same top-1 everywhere: {r['same_top1_every_position']}")
    results["runs"][name] = r
    del model
    gc.collect()


run("all fixes")
run("no_qk_norm", break_it="no_qk_norm")
run("rope_10000", break_it="rope_10000")
run("swap_up_gate", break_it="swap_up_gate")
run("my_tokenizer", wrong_tokenizer=True)

ok = results["runs"]["all fixes"]
passed = ok["max_logit_diff"] < 0.01 and ok["same_top1_every_position"] and ok["chat_answer"].strip() == ref_answer.strip()
broken = [n for n in ("no_qk_norm", "rope_10000", "swap_up_gate", "my_tokenizer")
          if results["runs"][n]["chat_answer"].strip() != ref_answer.strip()]
results["verdict"] = {"match": passed, "breaks_that_changed_the_answer": broken}
say(f"\n== Verdict: my code matches Hugging Face: {passed}. Removing a fix changed the answer for: {broken}")
say(f"   time: {time.time() - t0:.0f} s")

(OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
(OUT / "RUN_LABEL.txt").write_text(
    "What: Qwen3-1.7B weights run in MY transformer code (src), checked against Hugging Face's Qwen3.\n"
    "Why: prove the added pieces (QK-norm, RoPE base 1e6, up/gate mapping, Qwen tokenizer) are right and needed.\n"
    f"Result: max score difference {ok['max_logit_diff']}, same top-1 everywhere {ok['same_top1_every_position']}, "
    f"answer {ok['chat_answer']!r} vs reference {ref_answer!r}. Breaks that changed the answer: {broken}\n"
    f"Verdict: {'valid: my code reproduces Qwen3' if passed else 'FAILED: my code does not match the reference'}\n",
    encoding="utf-8")
print(f"\nSaved in {OUT}")
