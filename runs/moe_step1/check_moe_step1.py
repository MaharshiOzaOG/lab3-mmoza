r"""
MOE STEP 1 checks (CPU only). Run from the backup folder:
    $env:CUDA_VISIBLE_DEVICES=""; $env:PYTHONPATH="."; .venv\Scripts\python.exe runs\moe_step1\check_moe_step1.py
1. Parameter counts: dense base_quick vs MoE option B (total and used per token).
2. The new one-pass-per-expert code gives the same output as the old (k, expert) loop.
3. Routing recording on/off does not change the model's output.
4. Recorder: picks add up to tokens x top_k x layers; padding is not counted.
5. Labels: print 3 examples token by token (type / part) to check by eye.
6. Probe snapshot runs on the real probe set.
"""
import json
import torch
import yaml

from src.analysis.routing import (PARTS, TASKS, TYPES, RoutingRecorder, build_type_table, encode_labeled,
                                  load_probe, probe_snapshot)
from src.components.feedforward import DeepSeekMoE, MixtureOfExperts
from src.model.config import ModelConfig
from src.model.language_model import TransformerLanguageModel
from src.tokenizer.loading import load_tokenizer

torch.manual_seed(0)
tok = load_tokenizer("assets/tokenizers/english_bytebpe_8k.json")


def config_from_yaml(path):
    m = yaml.safe_load(open(path))["model"]
    return ModelConfig(vocab_size=tok.vocab_size, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                       eos_token_id=tok.eos_token_id, **m)


# 1 ------------------------------------------------------------------
dense = TransformerLanguageModel(config_from_yaml("configs/base_quick.yaml"))
moe = TransformerLanguageModel(config_from_yaml("configs/moe_b.yaml"))
count = lambda m: sum(p.numel() for p in m.parameters())
ffn = moe.layers[0].ffn
one_expert = count(ffn.experts[0])
used = count(moe) - 6 * 8 * one_expert + 6 * 2 * one_expert       # drop the 6 routed experts a token does not use
print(f"1. dense base_quick: {count(dense):,}   MoE B total: {count(moe):,}   MoE B used per token: {used:,}")
print(f"   one expert: {one_expert:,} weights (SwiGLU 384 -> {ffn.experts[0].linear2.in_features} -> 384), "
      f"router {count(ffn.gate):,} per layer")
assert abs(used - count(dense)) / count(dense) < 0.01

# 2 ------------------------------------------------------------------
def old_loop(m, x):
    """The code before MOE STEP 1: loop over (k, expert)."""
    flat = x.reshape(-1, x.size(-1))
    if isinstance(m, DeepSeekMoE):
        s = torch.sigmoid(m.gate(flat)); _, idx = torch.topk(s + m.expert_bias, m.top_k, dim=-1)
        w = s.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        out = sum(e(flat) for e in m.shared)
    else:
        g = m.gate(flat); sc, idx = torch.topk(g, m.top_k, dim=-1); w = torch.softmax(sc, -1)
        out = torch.zeros_like(flat)
    for k in range(m.top_k):
        for e in range(m.num_experts):
            rows = (idx[:, k] == e).nonzero(as_tuple=True)[0]
            if rows.numel():
                out = out.index_add(0, rows, m.experts[e](flat[rows]) * w[rows, k:k + 1])
    return out.view_as(x)

for m in [DeepSeekMoE(384, 1024, 8, 2, 1, dropout=0.0, expert_type="swiglu"),
          MixtureOfExperts(384, 1024, 4, 2, dropout=0.0, activation="silu", expert_type="plain")]:
    m.eval(); x = torch.randn(3, 20, 384)
    diff = (m(x) - old_loop(m, x)).abs().max().item()
    print(f"2. {type(m).__name__}: new vs old loop, max difference {diff:.2e}")
    assert diff < 1e-5

# 3 + 4 ----------------------------------------------------------------
moe.eval()
rec = RoutingRecorder(moe)
ids = torch.randint(3, 8192, (2, 40)); ids[1, 30:] = tok.pad_token_id       # second row has 10 padding tokens
valid = (ids != tok.pad_token_id).long()
off, _ = moe(ids)
rec.on(); on, _ = moe(ids)
assert torch.equal(off, on), "recording changed the output"
print("3. recording on/off: identical logits")
task = torch.full_like(ids, TASKS.index("count")); typ = torch.zeros_like(ids); part = torch.zeros_like(ids)
rec.collect(task, typ, part, valid)
expected = int(valid.sum()) * 2 * 6
got = int(rec.counts.sum())
print(f"4. picks recorded {got:,} = real tokens {int(valid.sum())} x top-2 x 6 layers = {expected:,}")
assert got == expected and int(rec.tokens.sum()) == int(valid.sum())
summary = rec.layer_summary(); rows = rec.label_rows()
print(f"   layer summary rows {len(summary)} (6 layers x 8 experts), label rows {len(rows)}; "
      f"shares per layer add to 1: {abs(sum(r['share'] for r in summary if r['layer'] == 0) - 1) < 1e-3}")
rec.off()

# 5 ------------------------------------------------------------------
table = build_type_table(tok)
probe_lines = [json.loads(l) for l in open("output/moe_probe_v1/probe.jsonl", encoding="utf-8")]
show = [next(e for e in probe_lines if e["task"] == t) for t in ("story", "count", "multiply")]
print("5. labels (token | type | part):")
for ex in show:
    if ex["task"] == "story":
        i, ty, pa = encode_labeled(tok, table, "story", story_text=ex["text"])
    else:
        i, ty, pa = encode_labeled(tok, table, ex["task"], ex["prompt"], ex["completion"])
    cells = [f"{tok.decode([a], skip_special_tokens=False)!r}|{TYPES[b]}|{PARTS[c]}" for a, b, c in zip(i, ty, pa)]
    print(f"   [{ex['task']}] {len(i)} tokens. first 14: " + "  ".join(cells[:14]))
    print(f"   [{ex['task']}] last 12:  " + "  ".join(cells[-12:]))

# 6 ------------------------------------------------------------------
probe = load_probe("output/moe_probe_v1/probe.jsonl", tok, table)
snap = probe_snapshot(moe, rec, probe, torch.device("cpu"))
print(f"6. probe set: {len(probe)} examples, longest {max(len(p['ids']) for p in probe)} tokens; "
      f"snapshot of all {len(snap)}: {len(json.dumps(snap, separators=(',', ':'))) // 1024} KB; example 0, layer 0, token 5 -> "
      f"experts {snap[0]['experts'][0][5]} weights {snap[0]['weights'][0][5]}")
print("ALL CHECKS PASS")
