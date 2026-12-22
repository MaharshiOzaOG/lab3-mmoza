"""QWEN SAVE 4-BIT: save my 4-bit Qwen3-1.7B once (models\\Qwen3-1.7B-4bit-mine, ~1.3 GB), then prove the saved copy
gives the SAME logits as the 4-bit model made at load time.

Run:  .venv\\Scripts\\python.exe scripts\\qwen_save_4bit.py
Writes: models\\Qwen3-1.7B-4bit-mine\\  +  runs\\qwen_save_4bit_<time>\\RUN_LABEL.txt
"""
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import qwen  # noqa: E402

tok = qwen.QwenTokenizer()
prompts = [tok.chat_prompt("What is 17 * 23?", think=True), tok.chat_prompt("Name three colors.", think=False)]


def logits_of(model):
    return [model(torch.tensor([tok.encode(p)]))[0][0] for p in prompts]


t = time.time()
print("1) 4-bit made at load time from the full weights...", flush=True)
m = qwen.load_my_qwen_4bit()
before = logits_of(m)
print("2) saving...", flush=True)
from safetensors.torch import save_file  # noqa: E402
import shutil  # noqa: E402
sd = m.model.state_dict()
sd.pop("lm_head.weight", None) if m.config.tie_word_embeddings else None
sd = {k: v.detach().cpu().contiguous() for k, v in sd.items()}
out = qwen.FOUR_BIT_DIR
out.mkdir(parents=True, exist_ok=True)
save_file(sd, str(out / qwen.FOUR_BIT_FILE), metadata={"format": "pt", "source": "Qwen/Qwen3-1.7B, NF4 by my code"})
for f in qwen._COPY_FILES:
    if (qwen.DEFAULT_DIR / f).exists():
        shutil.copy2(qwen.DEFAULT_DIR / f, out / f)
size = (out / qwen.FOUR_BIT_FILE).stat().st_size / 1e9
del m, sd
gc.collect()
torch.cuda.empty_cache()

print("3) loading the SAVED copy...", flush=True)
m2 = qwen.load_my_qwen_4bit_saved()
after = logits_of(m2)
diffs = [float((a - b).abs().max()) for a, b in zip(before, after)]
same_next = [int(a[-1].argmax()) == int(b[-1].argmax()) for a, b in zip(before, after)]
ok = max(diffs) == 0.0
print(f"max |logit difference| per prompt: {diffs}; same next token: {same_next}")
print("PASS: identical" if ok else "FAIL: different")

folder = ROOT / "runs" / f"qwen_save_4bit_{datetime.now():%Y%m%d_%H%M%S}"
folder.mkdir(parents=True)
(folder / "RUN_LABEL.txt").write_text(
    "What: saved my 4-bit (NF4) Qwen3-1.7B to models\\Qwen3-1.7B-4bit-mine and reloaded it.\n"
    "Why: a 1.3 GB copy to keep on Hugging Face, so SETUP need not download the 3.8 GB full weights.\n"
    f"Result: file {size:.2f} GB. Max logit difference saved vs made-at-load-time, 2 prompts: {diffs}. "
    f"Same next token: {same_next}. Took {time.time() - t:.0f} s.\n"
    f"Verdict: {'PASS - saved copy is identical' if ok else 'FAIL - do not use the saved copy'}.\n", encoding="utf-8")
print(f"Saved in {out}  ({size:.2f} GB). Label: {folder}")
sys.exit(0 if ok else 1)
