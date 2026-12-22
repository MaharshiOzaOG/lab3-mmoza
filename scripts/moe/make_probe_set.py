"""
MOE STEP 1: build the fixed PROBE SET for the routing logs.

The probe set is a small fixed list of dev examples. Every N training steps the model is run on
exactly these examples and the expert picked for every token is saved, so we can see how routing
changes during training. It must never be trained on: only dev splits are used here.

Now available: story (held-out val stories), count (reasoning_v8b dev), multiply (multiply_v1 dev, every size).
where / who / wordmath / mix do not exist yet (plan v3); re-run this script once they do.

Usage:  .venv\\Scripts\\python.exe scripts\\moe\\make_probe_set.py
Writes: output\\moe_probe_v1\\probe.jsonl and DATA_LABEL.txt  (refuses to overwrite)
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.tokenizer.loading import load_tokenizer

OUT = Path("output/moe_probe_v1")
PER_TASK = 50
random.seed(1234)


def story_examples(tokenizer):
    """50 stories from the held-out validation split of the packed pretraining data, cut to about 200 tokens."""
    folder = Path("output/packed/tinystories_300k")
    tokens = np.memmap(folder / "tokens.bin", dtype=np.uint16, mode="r")
    offsets = np.load(folder / "offsets.npy")
    lengths = np.load(folder / "lengths.npy")
    val_idx = np.load(folder / "val_idx.npy")
    picked = random.sample(list(val_idx), PER_TASK)
    out = []
    for i in picked:
        ids = tokens[offsets[i]: offsets[i] + lengths[i]].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True)
        words = text.split(" ")
        out.append({"task": "story", "source": f"tinystories_300k val #{int(i)}", "text": " ".join(words[:150])})
    return out


def jsonl_examples(path, task, n):
    lines = open(path, encoding="utf-8").read().splitlines()
    out = []
    for line in random.sample(lines, n):
        ex = json.loads(line)
        out.append({"task": task, "source": str(path), "prompt": ex["prompt"], "completion": ex["completion"]})
    return out


def main():
    if (OUT / "probe.jsonl").exists():
        sys.exit(f"{OUT / 'probe.jsonl'} already exists: not overwriting. Use a new folder name.")
    tokenizer = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")
    examples = story_examples(tokenizer)
    examples += jsonl_examples(Path("output/reasoning_v8b/dev.jsonl"), "count", PER_TASK)
    sizes = ["1x1", "1x2", "2x1", "2x2", "1x3", "3x1", "2x3", "3x2", "3x3"]
    per_size = [6] * 5 + [5] * 4                                # 50 in total, every size
    for size, n in zip(sizes, per_size):
        dev = Path("output/multiply_v1") / size / "dev.jsonl"
        if not dev.exists():                                    # 1x1 has no dev split (all 81 facts are training)
            dev = Path("output/multiply_v1") / size / "train.jsonl"
        examples += jsonl_examples(dev, "multiply", n)
    os.makedirs(OUT, exist_ok=True)
    with open(OUT / "probe.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    counts = {}
    for ex in examples:
        counts[ex["task"]] = counts.get(ex["task"], 0) + 1
    label = (
        "Data:     moe_probe_v1 (fixed probe set for MoE routing logs)\n"
        "Made by:  scripts\\moe\\make_probe_set.py (seed 1234), 2026-12-22\n"
        f"What:     {len(examples)} examples: {counts}\n"
        "From:     story = tinystories_300k validation split; count = reasoning_v8b dev; multiply = multiply_v1 dev\n"
        "          (1x1 has no dev split: its 81 facts are all training, so 1x1 examples come from its train file).\n"
        "Rule:     never train on these. where / who / wordmath / mix get added when their data exists.\n"
    )
    (OUT / "DATA_LABEL.txt").write_text(label, encoding="utf-8")
    print(label)


if __name__ == "__main__":
    main()
