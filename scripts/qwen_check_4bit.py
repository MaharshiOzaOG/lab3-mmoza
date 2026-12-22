"""QWEN CHECK 4-BIT: MY code with 4-bit weights on the graphics card. Is it still right, small and fast?  (~5 min)

Part 1  Reference: Hugging Face's Qwen3, full float32 on the CPU (the "true" scores).
Part 2  MY code, 4-bit on the GPU.
Part 3  Hugging Face's Qwen3, 4-bit on the GPU (same 4-bit method), as a fair yardstick:
        4-bit always changes the scores a little. Mine should be about as close to the truth as Hugging Face's 4-bit.
For each: top 5 next words, the 12+7 answer, % of positions with the same top-1 word as the truth,
GPU memory used, speed (tokens/s).

Run:  .venv\\Scripts\\python.exe scripts\\qwen_check_4bit.py
Writes: runs\\qwen_check_4bit_<time>\\report.txt, results.json, RUN_LABEL.txt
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
from src.qwen import DEFAULT_DIR, HFQwen4bit, QwenTokenizer, load_my_qwen_4bit  # noqa: E402

OUT = ROOT / "runs" / f"qwen_check_4bit_{datetime.now():%Y%m%d_%H%M%S}"
OUT.mkdir(parents=True)
TOK = QwenTokenizer()
PLAIN = "The capital of France is"
CHAT = TOK.chat_prompt("What is 12 + 7? Reply with just the number.", think=False)
LONG = TOK.chat_prompt("Explain in a few sentences why the sky is blue.", think=False)
plain_ids, chat_ids = TOK.encode(PLAIN), TOK.encode(CHAT)
lines, results = [], {}


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def top5(logits):
    p = torch.softmax(logits[0, -1].float(), -1)
    v, i = p.topk(5)
    return [[TOK.decode([j]), round(float(x), 4)] for j, x in zip(i.tolist(), v.tolist())]


@torch.no_grad()
def greedy(call, ids, n):
    logits, _, past = call(torch.tensor([ids]), past_kvs=None, use_cache=True)
    out, t = [], time.time()
    for _ in range(n):
        nxt = int(logits[0, -1].argmax())
        if nxt in TOK.stop_ids:
            break
        out.append(nxt)
        logits, _, past = call(torch.tensor([[nxt]]), past_kvs=past, use_cache=True)
    return TOK.decode(out), len(out) / max(time.time() - t, 1e-9)


# ---------------------------------------------------------------- Part 1: truth
say("== Part 1: Hugging Face float32 on the CPU (the truth)")
from transformers import AutoModelForCausalLM  # noqa: E402
hf = AutoModelForCausalLM.from_pretrained(str(DEFAULT_DIR), dtype=torch.float32, use_kernels=False).eval()
with torch.no_grad():
    ref_plain, ref_chat = hf(input_ids=torch.tensor([plain_ids])).logits, hf(input_ids=torch.tensor([chat_ids])).logits
    g = hf.generate(torch.tensor([chat_ids]), max_new_tokens=12, do_sample=False)
ref_answer = TOK.decode([t for t in g[0, len(chat_ids):].tolist() if t not in TOK.stop_ids])
say(f"   top 5: {top5(ref_plain)}   12+7 answer: {ref_answer!r}")
del hf
gc.collect()


def test(name, make):
    say(f"\n== {name}")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    model = make()
    load_s = time.time() - t
    weights_gb = torch.cuda.memory_allocated() / 1e9
    with torch.no_grad():
        lp = model(torch.tensor([plain_ids]))[0]
        lc = model(torch.tensor([chat_ids]))[0]
    answer, _ = greedy(model, chat_ids, 12)
    text, speed = greedy(model, TOK.encode(LONG), 120)
    agree = float(torch.cat([(lp.argmax(-1) == ref_plain.argmax(-1)).flatten(),
                             (lc.argmax(-1) == ref_chat.argmax(-1)).flatten()]).float().mean())
    r = {"top5": top5(lp), "answer_12_plus_7": answer, "same_top1_as_truth": round(agree, 3),
         "max_score_diff_vs_truth": round(max(float((lp - ref_plain).abs().max()), float((lc - ref_chat).abs().max())), 3),
         "gpu_gb_weights": round(weights_gb, 2), "gpu_gb_peak": round(torch.cuda.max_memory_allocated() / 1e9, 2),
         "tokens_per_s": round(speed, 1), "load_s": round(load_s), "sky_text": text}
    say(f"   top 5: {r['top5']}")
    say(f"   12+7 answer: {answer!r}   same top-1 as truth: {agree:.0%}   biggest score diff: {r['max_score_diff_vs_truth']}")
    say(f"   GPU memory: weights {r['gpu_gb_weights']} GB, peak {r['gpu_gb_peak']} GB   speed {r['tokens_per_s']} tokens/s")
    say(f"   sky text: {text[:300]!r}")
    results[name] = r
    del model
    gc.collect()
    torch.cuda.empty_cache()


test("MY code, 4-bit, GPU", load_my_qwen_4bit)
test("Hugging Face, 4-bit, GPU", HFQwen4bit)

mine = results["MY code, 4-bit, GPU"]
passed = (mine["answer_12_plus_7"].strip() == ref_answer.strip() and mine["top5"][0][0] == top5(ref_plain)[0][0]
          and mine["gpu_gb_peak"] < 3.5)
say(f"\n== Verdict: {'PASS' if passed else 'FAIL'} (right answer, same top word as the truth, fits under 3.5 GB)")
(OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
(OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "RUN_LABEL.txt").write_text(
    "What: MY code running Qwen3-1.7B with 4-bit (NF4, bitsandbytes) Linear layers on the RTX 3050, vs float32 truth and HF 4-bit.\n"
    "Why: Maharshi asked for my code on the GPU, small enough for 4 GB.\n"
    f"Result: answer {mine['answer_12_plus_7']!r} (truth {ref_answer!r}), same top-1 as truth {mine['same_top1_as_truth']:.0%} "
    f"(HF 4-bit {results['Hugging Face, 4-bit, GPU']['same_top1_as_truth']:.0%}), GPU peak {mine['gpu_gb_peak']} GB, "
    f"{mine['tokens_per_s']} tokens/s (HF 4-bit {results['Hugging Face, 4-bit, GPU']['tokens_per_s']}).\n"
    f"Verdict: {'valid: my code runs Qwen3 in 4-bit on the GPU' if passed else 'FAILED: see report.txt'}\n",
    encoding="utf-8")
print(f"\nSaved in {OUT}")
