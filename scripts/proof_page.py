#!/usr/bin/env python3
r"""REASONING v5: turn the proof scores (scripts\prove_reasoning.py) into one web page.

usage:
  .venv\Scripts\python.exe scripts\proof_page.py --proof runs\reasoning_v5\proof.json --out docs_local\reasoning_proof.html
"""
import argparse
import html
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--proof", default="runs/reasoning_v5/proof.json")
ap.add_argument("--out", default="docs_local/reasoning_proof.html")
a = ap.parse_args()
models = json.load(open(a.proof, encoding="utf-8"))
best = models[-1]                                                  # the examples come from the last model
COLORS = ["#94a3b8", "#60a5fa", "#22c55e", "#a855f7"]


def bar(label, value, color):
    return (f'<div class="bar"><span class="bl">{html.escape(label)}</span>'
            f'<span class="bt"><span class="bf" style="width:{100 * value:.1f}%;background:{color}"></span></span>'
            f"<b>{100 * value:.1f}%</b></div>")


def bars(get, guess=None):
    rows = [bar(guess[0], guess[1], "#e2e8f0")] if guess else []
    return "".join(rows + [bar(m["name"], get(m), COLORS[i % len(COLORS)]) for i, m in enumerate(models)])


def story(part):
    """One question and what the model wrote, with the asked word and its numbers highlighted."""
    word = re.search(r'Question: .* the word "([a-z]+)"', part["prompt"]).group(1)
    passage = part["prompt"].split("\nQuestion:")[0]
    mark = lambda t: re.sub(rf"\b({word})\b", r"<mark>\1</mark>", html.escape(t, quote=False), flags=re.IGNORECASE)
    steps = re.sub(r"\((\d+)\)", r'<b class="n">\1</b>', mark(part["text"]))
    said = re.search(r"Answer:\s*(-?\d+)", part["text"])
    ok = said is not None and int(said.group(1)) == part["answer"]
    return (f'<div class="s"><div class="t">{mark(passage)}</div>'
            f'<details><summary>what the model wrote</summary><div class="t">{steps}</div></details>'
            f'<div class="{"ok" if ok else "bad"}">Model: {said.group(1) if said else "no answer"} &nbsp; Truth: {part["answer"]}</div></div>')


examples = "".join(
    f'<div class="ex"><div class="q">How many times does "<b>{re.search(chr(34) + "([a-z]+)" + chr(34) + " appear", e["original"]["prompt"]).group(1)}</b>" appear?</div>'
    f'<div class="cols"><div><h4>The story</h4>{story(e["original"])}</div>'
    f'<div><h4>One copy taken out</h4>{story(e["taken_out"])}</div>'
    f'<div><h4>One copy put in</h4>{story(e["put_in"])}</div></div></div>'
    for e in best["examples"][:6])

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Does the model really count?</title>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;max-width:1080px;margin:30px auto;padding:0 18px;color:#111827;line-height:1.5}}
h1{{font-size:26px;margin-bottom:4px}} h2{{margin-top:34px;border-bottom:2px solid #e5e7eb;padding-bottom:4px}} h4{{margin:6px 0}}
.bar{{display:flex;align-items:center;gap:10px;margin:7px 0;font-size:15px}} .bl{{width:230px}}
.bt{{flex:1;background:#f3f4f6;border-radius:4px;height:22px;max-width:560px}} .bf{{display:block;height:22px;border-radius:4px}}
.ex{{border:1px solid #e5e7eb;border-radius:10px;padding:10px 14px;margin:14px 0;background:#f9fafb}} .q{{font-size:16px;margin-bottom:6px}}
.cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}}
.t{{white-space:pre-wrap;font-size:14px;background:#fff;border:1px solid #e5e7eb;border-radius:6px;padding:8px 10px}}
mark{{background:#fde68a;border-radius:3px;padding:0 2px}} .n{{background:#22c55e;color:#fff;border-radius:9px;padding:0 6px;font-size:12px}}
.ok{{color:#15803d;font-weight:600;margin-top:6px}} .bad{{color:#b91c1c;font-weight:600;margin-top:6px}}
summary{{cursor:pointer;color:#1d4ed8;margin:6px 0}} .small{{color:#4b5563;font-size:14px}} code{{background:#f3f4f6;padding:1px 5px;border-radius:4px}}
</style></head><body>
<h1>Does the model really count?</h1>
<p class="small">Task: how many times is a word in a short story? All stories here were never used for training.</p>

<h2>Test 1: fair questions</h2>
<p>Every word is asked equally often with the answer 0, 1, 2 and 3.</p>
{bars(lambda m: m["right"], ("Pure guessing", 0.25))}
{bar("Sees if the word is there, then guesses", 0.50, "#e2e8f0")}

<h2>Test 2: change one word in the story</h2>
<h4>One copy taken out: the answer goes down by exactly 1</h4>
{bars(lambda m: m["taken_out"]["changed_as_it_should"])}
<h4>One copy put in: the answer goes up by exactly 1</h4>
{bars(lambda m: m["put_in"]["changed_as_it_should"])}
<h4>A different word taken out: the answer stays the same</h4>
{bars(lambda m: m["other_word"]["changed_as_it_should"])}

<h2>Test 3: every step is right, not only the final number</h2>
{bars(lambda m: m["every_step"])}

<h2>See it: {html.escape(best["name"])}</h2>
<p class="small">The first {min(6, len(best["examples"]))} questions of the test, not hand-picked. Yellow = the asked word. Green = the number the model gave it.</p>
{examples}

<h2>Try it yourself</h2>
<p>Type your own story and word: <code>.venv\\Scripts\\python.exe scripts\\ask_reasoning.py --ckpt {html.escape(best["checkpoint"])}</code></p>
<details><summary>Numbers behind the bars</summary><pre class="t">{html.escape(json.dumps([{k: v for k, v in m.items() if k != "examples"} for m in models], indent=1))}</pre></details>
</body></html>"""
with open(a.out, "w", encoding="utf-8") as f:
    f.write(page)
print("wrote", a.out)
