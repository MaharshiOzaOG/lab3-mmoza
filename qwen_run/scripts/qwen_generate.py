"""QWEN GENERATE: one thinking answer from Qwen3-1.7B, printed word by word.

  --backend mine     MY code (src), CPU, float32. Slow: about 1-3 tokens a second.
  --backend mine4bit MY code with 4-bit weights on the graphics card (~1.5 GB).
  --backend hf4bit   Hugging Face's Qwen3 in 4-bit on the graphics card (~1.5 GB). Fast.

Run:  .venv\\Scripts\\python.exe scripts\\qwen_generate.py --backend mine --question "What is 17 * 23?"
Cap: prompt + thinking + answer <= 4096 tokens (--max-new-tokens limits the answer further).
Writes: runs\\qwen_generate_<time>_<backend>\\answer.txt + RUN_LABEL.txt
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.qwen import MAX_LEN, HFQwen4bit, QwenTokenizer, load_my_qwen, load_qwen_4bit_any  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["mine", "mine4bit", "hf4bit"], default="mine")
ap.add_argument("--question", default="What is 17 * 23?")
ap.add_argument("--no-think", action="store_true")
ap.add_argument("--max-new-tokens", type=int, default=MAX_LEN)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def sample(logits, temperature=0.6, top_k=20, top_p=0.95):
    """Qwen's own suggested settings for thinking. (Greedy makes it repeat itself.)"""
    logits = logits.float() / temperature
    v, i = logits.topk(top_k)                    # keep the 20 best
    p = torch.softmax(v, -1)
    keep = (p.cumsum(-1) - p) < top_p            # then the smallest set covering 95%
    p = p * keep
    return int(i[torch.multinomial(p / p.sum(), 1)])


torch.manual_seed(args.seed)
tok = QwenTokenizer()
print(f"Loading ({args.backend})...", flush=True)
t = time.time()
model = {"mine": load_my_qwen, "mine4bit": load_qwen_4bit_any, "hf4bit": HFQwen4bit}[args.backend]()
print(f"Loaded in {time.time() - t:.0f} s", flush=True)

prompt = tok.chat_prompt(args.question, think=not args.no_think)
ids = tok.encode(prompt)
n_max = min(args.max_new_tokens, MAX_LEN - len(ids))
print("-" * 60 + "\n" + prompt, end="", flush=True)

out, t = [], time.time()
with torch.no_grad():
    logits, _, past = model(torch.tensor([ids]), past_kvs=None, use_cache=True)
    for _ in range(n_max):
        nxt = sample(logits[0, -1])
        if nxt in tok.stop_ids:
            break
        out.append(nxt)
        print(tok.decode([nxt]), end="", flush=True)
        logits, _, past = model(torch.tensor([[nxt]]), past_kvs=past, use_cache=True)
secs = time.time() - t
text = tok.decode(out)
print(f"\n" + "-" * 60 + f"\n{len(out)} tokens in {secs:.0f} s ({len(out) / max(secs, 1e-9):.1f} tokens/s)")

folder = ROOT / "runs" / f"qwen_generate_{datetime.now():%Y%m%d_%H%M%S}_{args.backend}"
folder.mkdir(parents=True)
(folder / "answer.txt").write_text(prompt + text, encoding="utf-8")
(folder / "RUN_LABEL.txt").write_text(
    f"What: one Qwen3-1.7B answer, backend={args.backend} ({ {'mine': 'MY code, CPU float32', 'mine4bit': 'MY code, 4-bit, GPU', 'hf4bit': 'Hugging Face 4-bit, GPU'}[args.backend] }).\n"
    f"Why: show the thinking model works. Question: {args.question!r}, thinking={'off' if args.no_think else 'on'}, seed {args.seed}.\n"
    f"Result: {len(out)} tokens in {secs:.0f} s. Answer saved in answer.txt.\n"
    "Verdict: read answer.txt (one sample, not a score).\n", encoding="utf-8")
print(f"Saved in {folder}")
