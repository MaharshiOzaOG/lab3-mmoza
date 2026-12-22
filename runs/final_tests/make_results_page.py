"""Builds RESULTS.html (backup folder) from the run outputs. Run from the backup folder."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
gen = json.load(open(ROOT / "runs/final_tests/generation.json", encoding="utf-8"))
rag = json.load(open(ROOT / "runs/rag_eval/rag_sft_quick.json", encoding="utf-8"))


def read_csv(path):
    rows = []
    for line in open(path):
        step, loss = line.strip().split(",")
        rows.append((int(step), float(loss)))
    return rows


train = read_csv(ROOT / "checkpoints/base_quick/train_log.csv")
val = read_csv(ROOT / "checkpoints/base_quick/val_log.csv")


def loss_chart(train, val, w=640, h=260, pad=40):
    max_step = max(s for s, _ in train)
    lo, hi = 1.4, 4.0

    def x(s):
        return pad + (w - 2 * pad) * s / max_step

    def y(v):
        v = min(max(v, lo), hi)
        return h - pad - (h - 2 * pad) * (v - lo) / (hi - lo)

    train_pts = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in train)
    val_pts = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in val)
    grid = ""
    for v in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        grid += f'<line x1="{pad}" x2="{w-pad}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/>'
        grid += f'<text x="{pad-6}" y="{y(v)+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{v}</text>'
    for s in range(0, max_step + 1, 2000):
        grid += f'<text x="{x(s):.1f}" y="{h-pad+16}" text-anchor="middle" font-size="11" fill="#6b7280">{s}</text>'
    dots = "".join(f'<circle cx="{x(s):.1f}" cy="{y(v):.1f}" r="3.5" fill="#dc2626"/>' for s, v in val)
    return f"""<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">
{grid}
<polyline points="{train_pts}" fill="none" stroke="#93c5fd" stroke-width="1.5"/>
<polyline points="{val_pts}" fill="none" stroke="#dc2626" stroke-width="2"/>{dots}
<text x="{w/2}" y="{h-6}" text-anchor="middle" font-size="12" fill="#374151">weight updates</text>
<rect x="{w-200}" y="14" width="12" height="3" fill="#93c5fd"/><text x="{w-182}" y="19" font-size="12">train loss (every 50)</text>
<rect x="{w-200}" y="32" width="12" height="3" fill="#dc2626"/><text x="{w-182}" y="37" font-size="12">val loss (every 1000)</text>
</svg>"""


def bar_chart(rows, w=560):
    """rows = [(label, percent, color)]"""
    out = ""
    for label, pct, color in rows:
        out += f"""<div class="bar"><span class="bl">{html.escape(label)}</span>
<span class="bt"><span class="bf" style="width:{pct}%;background:{color}"></span></span><b>{pct:.1f}%</b></div>"""
    return out


s0 = gen["samples"][0]
s3 = gen["samples"][3]
nd = rag["new_document_test"]

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Backup results: optionals, RAG, reasoning</title>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;max-width:900px;margin:30px auto;padding:0 18px;color:#111827;line-height:1.5}}
h1{{font-size:26px;margin-bottom:4px}} h2{{margin-top:34px;border-bottom:2px solid #e5e7eb;padding-bottom:4px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}}
.card{{border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px;background:#f9fafb}}
.card b{{font-size:24px;display:block}} .card span{{color:#4b5563;font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border:1px solid #e5e7eb;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#f3f4f6}} .ok{{color:#15803d;font-weight:600}} .bad{{color:#b91c1c;font-weight:600}} .meh{{color:#b45309;font-weight:600}}
.sample{{background:#f8fafc;border-left:4px solid #60a5fa;padding:8px 12px;margin:8px 0;white-space:pre-wrap;font-size:14px}}
.bar{{display:flex;align-items:center;gap:10px;margin:6px 0;font-size:14px}} .bl{{width:210px}}
.bt{{flex:1;background:#f3f4f6;border-radius:4px;height:18px;max-width:380px}} .bf{{display:block;height:18px;border-radius:4px}}
code{{background:#f3f4f6;padding:1px 5px;border-radius:4px}} details{{margin:8px 0}} summary{{cursor:pointer;color:#1d4ed8}}
.small{{color:#6b7280;font-size:13px}}
</style></head><body>
<h1>Backup project results</h1>
<div class="small">Folder: M:\\College\\Study\\lab3-mmoza_backup_completed_optionals &middot; 2026-12-21 &middot; all on the RTX 3050 4 GB laptop GPU</div>

<div class="cards">
<div class="card"><b>1.66</b><span>val loss of the base model (perplexity 5.3, started at 9.0)</span></div>
<div class="card"><b>12.6 M</b><span>parameters, about 50 MB</span></div>
<div class="card"><b>100%</b><span>RAG answers on 720 held-out questions (5.6% without RAG)</span></div>
<div class="card"><b>66%</b><span>reasoning (counting) accuracy after SFT, from 0%</span></div>
<div class="card"><b>37 / 37</b><span>unit tests pass; all feature, RAG and reasoning checks pass</span></div>
</div>

<h2>1. Bugs fixed</h2>
<table><tr><th>Bug</th><th>Fix</th><th>Effect</th></tr>
<tr><td><code>_init_weights</code> was only <code>pass</code></td><td>Weights normal(0, 0.02), biases 0, padding row 0</td><td>Smoke test val loss 6.8 &rarr; 5.67</td></tr>
<tr><td>Token vectors drowned by the sine/cosine position signal</td><td>Multiply token vectors by &radic;d_model (sinusoidal only)</td><td class="ok">Smoke test val loss 5.67 &rarr; 4.16</td></tr>
<tr><td><code>submission/model_config.json</code> did not match <code>best_model.pt</code></td><td>Config now written from the checkpoint itself</td><td>standalone_inference.py runs</td></tr>
<tr><td>Tokenizer save/load test failed on Windows</td><td>Uses pytest's temp folder</td><td>37 / 37 tests pass</td></tr>
<tr><td>Batch 24 overflowed the 4 GB GPU into shared memory</td><td>Batch 12 &times; 2 accumulation steps (same 24 per update)</td><td>1 &rarr; 7.5 steps/s</td></tr>
</table>

<h2>2. Optional features (all switches in the yaml)</h2>
<table><tr><th>Feature</th><th>Switch</th><th>Check</th></tr>
<tr><td>RoPE, learned positions</td><td><code>pos_encoding_type: rope | learned</code></td><td class="ok">PASS</td></tr>
<tr><td>RMSNorm</td><td><code>norm_type: rmsnorm</code></td><td class="ok">PASS</td></tr>
<tr><td>GLU, SwiGLU, GeGLU</td><td><code>ffn_type: glu | swiglu | geglu</code></td><td class="ok">PASS</td></tr>
<tr><td>Grouped-query attention</td><td><code>attention_type: gqa</code>, <code>num_kv_heads</code></td><td class="ok">PASS</td></tr>
<tr><td>Mixture of experts (+ DeepSeek-style)</td><td><code>ffn_type: moe | moe_ds</code></td><td class="ok">PASS</td></tr>
<tr><td>KV cache, top-p</td><td><code>generate(use_cache=True, top_p=...)</code></td><td class="ok">PASS, same tokens with and without cache</td></tr>
<tr><td>Encoder layer, cross-attention</td><td>filled in</td><td class="ok">PASS</td></tr>
</table>

<h2>3. Base model training</h2>
<p>Model: <b>RoPE + RMSNorm + SwiGLU + GQA</b>, d_model 384, 6 layers, 6 query heads sharing 2 key/value heads, SwiGLU 1024, vocab 8192, context 512.<br>
Data: 290,108 TinyStories (60.8 M tokens), 1 epoch = 11,967 updates of 24 stories, about 55 minutes.</p>
{loss_chart(train, val)}
<p class="small">The full TinyStories set (2.05 M stories, 428 M tokens) is packed and ready in <code>output\\packed\\tinystories_full</code> for a bigger run. Not run: plan was to test on this quick model first.</p>

<h2>4. Story generation</h2>
<p><b>Sampled</b> (temperature 0.8, top-k 50, top-p 0.95):</p>
<div class="sample">{html.escape(s0["sampled"])}</div>
<div class="sample">{html.escape(s3["sampled"])}</div>
<p><b>Greedy</b> (always the top token) repeats more:</p>
<div class="sample">{html.escape(gen["samples"][2]["greedy"])}</div>
<table><tr><th>Measure</th><th>Result</th></tr>
<tr><td>Unique word pairs (distinct-2), sampled</td><td class="ok">{gen["distinct_2"]["sampled"]:.2f}</td></tr>
<tr><td>Unique word pairs (distinct-2), greedy</td><td class="meh">{gen["distinct_2"]["greedy"]:.2f} (loops like "too high and too high")</td></tr>
<tr><td>KV cache, 200 tokens on the GPU</td><td class="meh">{gen["tokens_per_second"]["kv_cache"]:.0f} vs {gen["tokens_per_second"]["no_cache"]:.0f} tokens/s without: no gain for a model this small. Same output.</td></tr>
<tr><td>KV cache, feature check (check_06)</td><td class="ok">9.72 s &rarr; 2.51 s, 3.9&times; faster, identical 200 tokens</td></tr>
</table>
<details><summary>All 5 prompts</summary>
{"".join(f'<p><b>{html.escape(s["prompt"])}</b></p><div class="sample">{html.escape(s["sampled"])}</div>' for s in gen["samples"])}
</details>

<h2>5. RAG</h2>
<p>Chunk text &rarr; BM25 search &rarr; top 3 passages put before the question &rarr; <code>tokenizer.encode</code> &rarr; model answers. Fine-tuned 10 min on 6,480 questions about 1,080 made-up children (random facts, so only retrieval can answer).</p>
{bar_chart([("RAG, 720 held-out questions", rag["accuracy"]["rag"] * 100, "#16a34a"),
            ("No RAG (closed book)", rag["accuracy"]["closed_book"] * 100, "#9ca3af"),
            ("Right passage in top 3", rag["retrieval_recall@3"] * 100, "#2563eb"),
            ("RAG, brand-new document (240 Q)", nd["rag_accuracy"] * 100, "#16a34a"),
            ("No RAG, brand-new document", nd["closed_book_accuracy"] * 100, "#9ca3af")])}
<p><b>My own test document</b> (<code>runs\\final_tests\\my_document.txt</code>):</p>
<table><tr><th>Question</th><th>RAG answer</th><th>Truth</th><th></th></tr>
<tr><td>Where does Sue Birch live?</td><td>Button Bay</td><td>Button Bay</td><td class="ok">right</td></tr>
<tr><td>What is the name of Ravi Moon's pet?</td><td>Pickle</td><td>Pickle</td><td class="ok">right</td></tr>
<tr><td>What does Ella Stone like to eat?</td><td>soup</td><td>soup</td><td class="ok">right</td></tr>
<tr><td>Where does Max Fern live? <span class="small">(written in free style)</span></td><td>Windy Hill</td><td>Sunny Vale</td><td class="bad">wrong</td></tr>
<tr><td>What is the name of Max Fern's pet? <span class="small">(free style)</span></td><td>Socks</td><td>Rocket</td><td class="bad">wrong</td></tr>
</table>
<p class="small">Limit found: it works on the fact-card style it was trained on. On free-style text it fails: the chunker merged Max's short paragraph into Ella's chunk, and the model read Ella's facts.</p>

<h2>6. Reasoning (SFT, then GRPO reinforcement learning)</h2>
<p>Task: count a word in 3&ndash;5 story lines. The model writes its steps between <code>&lt;think&gt;</code> tags, then <code>Answer: N</code>. 500 held-out questions.</p>
{bar_chart([("Base model (2 examples shown)", 0.0, "#9ca3af"),
            ("Always answer 1 (baseline)", 26.4, "#9ca3af"),
            ("After SFT", 66.0, "#16a34a"),
            ("After SFT + GRPO (200 steps)", 63.4, "#f59e0b")])}
<div class="sample">Question: How many times does the word "the" appear?   (truth 3)
SFT model: &lt;think&gt; line 1 has 0, total 0. line 2 has 0, total 0. line 3 has 1, total 1. line 4 has 1, total 2. line 5 has 1, total 3. &lt;/think&gt; Answer: 3</div>
<p class="small">Reasoning works: 100% correct format and 66% right answers. GRPO gave no gain (63.4%); its reward went up and down with no trend over 200 steps. Most errors: a wrong per-line count that then carries into the total.</p>

<h2>7. Checks</h2>
<table><tr><th>Check</th><th>Result</th></tr>
<tr><td>pytest (tests\\)</td><td class="ok">37 / 37 pass</td></tr>
<tr><td>Feature checks (runs\\feature_checks\\check_02..07)</td><td class="ok">6 / 6 PASS</td></tr>
<tr><td>RAG check (BM25 by hand, chunking, prompt fits 512)</td><td class="ok">PASS</td></tr>
<tr><td>Reasoning check (rewards, masking, GRPO step)</td><td class="ok">PASS</td></tr>
<tr><td>submission\\standalone_inference.py with the new model</td><td class="ok">runs; submission\\src synced from src (old model kept in submission\\_old_before_backup)</td></tr>
</table>

<h2>8. Where things are</h2>
<table>
<tr><td>Status and re-run commands</td><td><code>BACKUP_STATUS.txt</code></td></tr>
<tr><td>Base model</td><td><code>checkpoints\\base_quick\\best_model.pt</code> (config <code>configs\\base_quick.yaml</code>)</td></tr>
<tr><td>RAG model / reasoning models</td><td><code>checkpoints\\rag_sft_quick</code>, <code>checkpoints\\reasoning_quick_sft</code>, <code>checkpoints\\reasoning_quick_rl</code></td></tr>
<tr><td>Test outputs</td><td><code>runs\\final_tests\\</code> (re-run: <code>runs\\final_tests\\run_final_tests.ps1</code>, about 10 min)</td></tr>
<tr><td>Bigger model (not run, about 5 h)</td><td><code>.venv\\Scripts\\python.exe scripts\\train_model.py --config configs\\base_final.yaml</code></td></tr>
</table>
</body></html>"""

(ROOT / "RESULTS.html").write_text(page, encoding="utf-8")
print("wrote", ROOT / "RESULTS.html")
