"""
Build the two calling-pipeline pages from tools/calling_data.py:

    study_notes/calling_pipeline_train.html
    study_notes/calling_pipeline_inference.html

Run from the repo root:   python study_notes/tools/build_calling.py
Every spec is resolved to exact line numbers; a spec that no longer matches the code fails loudly.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from links import REPO_URL, ROOT, code_sha, file_lines, resolve  # noqa: E402
import calling_data as CD  # noqa: E402

NOTES = ROOT / "study_notes"
TORCH_DIR = Path(torch.__file__).parent
TORCH_SHA = torch.version.git_version
TORCH_URL = f"https://github.com/pytorch/pytorch/blob/{TORCH_SHA}/torch"
SHA = code_sha()
ERRORS: list[str] = []


# --------------------------------------------------------------------------- resolving

def _torch_resolve(spec: str):
    rel, _, text = spec[len("torch:"):].partition("@")
    lines = (TORCH_DIR / rel).read_text(encoding="utf-8").splitlines()
    first, _, second = text.partition("..")

    def find(needle, start):
        for i in range(start, len(lines) + 1):
            if needle in lines[i - 1]:
                return i
        raise KeyError(f"'{needle}' not in torch/{rel}")
    a = find(first, 1)
    b = find(second, a) if second else a
    return rel, a, b, lines


def _nth(spec: str, n: int):
    path, a, b = resolve(spec)
    if n == 1:
        return path, a, b
    needle = spec.split("@", 1)[1].split("..")[0]
    lines = file_lines(path)
    for _ in range(n - 1):
        a = next(i for i in range(a + 1, len(lines) + 1) if needle in lines[i - 1])
    return path, a, a


def ref_of(spec: str | None, nth: int = 1):
    """-> dict(url, label, code) or None."""
    if not spec:
        return None
    try:
        if spec.startswith("torch:"):
            rel, a, b, lines = _torch_resolve(spec)
            url = f"{TORCH_URL}/{rel}#L{a}" + (f"-L{b}" if b != a else "")
            return dict(url=url, label=f"torch/{rel}:{a}", code=lines[a - 1].strip(), file=f"torch/{rel}", torch=True)
        path, a, b = _nth(spec, nth)
        url = f"{REPO_URL}/blob/{SHA}/{path}"
        if a is None:
            return dict(url=url, label=path, code="", file=path, torch=False)
        url += f"#L{a}" if a == b else f"#L{a}-L{b}"
        code = file_lines(path)[a - 1].strip()
        if code.startswith("#") and "@" in spec:
            raise KeyError(f"resolved to a comment line {path}:{a}: {code}")
        lab = f"{path}:{a}" + (f"-{b}" if b != a else "")
        return dict(url=url, label=lab, code=code, file=path, torch=False)
    except KeyError as e:
        ERRORS.append(f"{spec}: {e}")
        return None


# --------------------------------------------------------------------------- flatten

def flatten(root):
    rows = []
    anchors = {}

    def walk(node, depth, parent_id, parent_name):
        i = len(rows)
        d = ref_of(node["d"])
        s = ref_of(node["s"], node["nth"])
        row = dict(id=i, depth=depth, parent=parent_id, parent_name=parent_name, name=node["name"], k=node["k"],
                   sum=node["sum"], ret=node["ret"], io=node["io"], warn=node["warn"], stage=node["stage"],
                   closed=node["closed"], runs=node["runs"], ref=node["ref"], d=d, s=s, kids=[])
        rows.append(row)
        if parent_id is not None:
            rows[parent_id]["kids"].append(i)
        name = node["name"]
        if name.startswith("TransformerLanguageModel.forward(") and "fwd" not in anchors:
            anchors["fwd"] = i
        if name.startswith("LanguageModelingLoss.forward") and "loss" not in anchors:
            anchors["loss"] = i
        if name.startswith("next(dataloader)") and "dl" not in anchors:
            anchors["dl"] = i
        for c in node["ch"]:
            walk(c, depth + 1, i, name)

    walk(root, 0, None, "—")
    for r in rows:
        if r["ref"] == "prev":
            sib = rows[r["parent"]]["kids"]
            r["ref_to"] = next(j for j in reversed(sib[: sib.index(r["id"])]) if rows[j]["k"] != "ref")
        elif r["ref"]:
            r["ref_to"] = anchors[r["ref"]]
    return rows


# --------------------------------------------------------------------------- render

KIND = {  # label, colour
    "entry": ("you run", "#6a4ce2"), "fn": ("your function", "#257de0"), "mod": ("your nn.Module", "#008a17"),
    "disp": ("__call__ hop", "#ee7fac"), "torch": ("PyTorch / library", "#666666"), "op": ("tensor op line", "#f2a600"),
    "loop": ("loop", "#f47230"), "out": ("output", "#ec4647"), "note": ("overview", "#191919"), "ref": ("same as", "#999999"),
}

STAGES_TRAIN = [("input", "Command"), ("config", "YAML config"), ("build", "Build model"), ("data", "Datasets"),
                ("trainer", "Trainer + AdamW"), ("train", "train()"), ("epoch", "Epoch"), ("batch", "Batch loop"),
                ("forward", "model.forward"), ("loss", "Loss"), ("backward", "backward()"), ("step", "Clip + step"),
                ("validate", "Validate"), ("save", "Save"), ("output", "best_model.pt")]
STAGES_INFER = [("input", "Command"), ("load", "Load ckpt"), ("build", "Build model"), ("generate", "generate()"),
                ("encode", "Encode prompt"), ("loop", "Token loop"), ("forward", "model.forward"), ("decode", "Decode"),
                ("output", "Text / JSON")]


def esc(x):
    return html.escape(x or "", quote=True)


def row_html(r):
    lab, col = KIND[r["k"]]
    cls = f"row k-{r['k']}" + (" closed" if r["closed"] else "")
    name = esc(r["name"])
    if r["d"]:
        name = f'<a class="nm" href="{r["d"]["url"]}" target="_blank" title="open the definition">{name}</a>'
    else:
        name = f'<span class="nm">{name}</span>'
    chip = ""
    if r["s"]:
        chip = (f'<a class="site{" tsite" if r["s"]["torch"] else ""}" href="{r["s"]["url"]}" target="_blank" '
                f'title="open the exact calling line">📞 {esc(r["s"]["label"])}</a>'
                f'<a class="code" href="{r["s"]["url"]}" target="_blank">{esc(r["s"]["code"][:140])}</a>')
    extra = ""
    if r["runs"]:
        extra += f'<span class="runs">⟳ {esc(r["runs"])}</span>'
    if r["warn"]:
        extra += f'<span class="warn">⚠ {esc(r["warn"])}</span>'
    if r.get("ref_to") is not None:
        extra += f'<a class="jump" href="#r{r["ref_to"]}" data-to="{r["ref_to"]}">↪ same as #{r["ref_to"]}</a>'
    if r["io"]:
        extra += f'<span class="io">{esc(r["io"])}</span>'
    tog = '<span class="tog">▾</span>' if r["kids"] else '<span class="tog leaf">•</span>'
    stage = f' data-stage="{r["stage"]}"' if r["stage"] else ""
    return (f'<div class="{cls}" id="r{r["id"]}" data-i="{r["id"]}"{stage} style="--c:{col}">'
            f'<div class="line">{tog}<span class="num">{r["id"]}</span><span class="kb">{lab}</span>{name}{extra}</div>'
            f'{"<div class=" + chr(34) + "callrow" + chr(34) + ">" + chip + "</div>" if chip else ""}')


def tree_html(rows):
    out = []

    def emit(i):
        r = rows[i]
        out.append(row_html(r))
        if r["kids"]:
            out.append(f'<div class="kids{" loopbox" if r["k"] == "loop" else ""}">')
            for k in r["kids"]:
                emit(k)
            out.append("</div>")
        out.append("</div>")
    emit(0)
    return "\n".join(out)


def card_data(rows):
    return {r["id"]: dict(n=r["name"], k=KIND[r["k"]][0], sum=r["sum"], ret=r["ret"], io=r["io"], by=r["parent_name"],
                          bypid=r["parent"], runs=r["runs"], warn=r["warn"],
                          d=r["d"]["label"] if r["d"] else "", s=r["s"]["label"] if r["s"] else "",
                          code=r["s"]["code"] if r["s"] else "") for r in rows}


def explainer(kind):
    M = "torch:nn/modules/module.py"
    h = {k: ref_of(f"{M}@{t}") for k, t in [
        ("call", "__call__: Callable[..., Any] = _wrapped_call_impl"), ("wrapped", "def _wrapped_call_impl"),
        ("impl", "def _call_impl"), ("fc", "forward_call = (self._slow_forward"), ("ret", "return forward_call(*args, **kwargs)")]}
    if kind == "train":
        site = ref_of("src/training/trainer.py::Trainer.train_epoch@logits, _ = self.model(input_ids, attention_mask=attention_mask)", 2)
        fwd = ref_of("src/model/language_model.py::TransformerLanguageModel.forward")
        caller = "Trainer.train_epoch"
        line = "logits, _ = self.model(input_ids, attention_mask=attention_mask)"
    else:
        site = ref_of("src/generation/generator.py::TextGenerator._generate_tokens@logits, _ = self.model(generated)")
        fwd = ref_of("src/model/language_model.py::TransformerLanguageModel.forward")
        caller = "TextGenerator._generate_tokens"
        line = "logits, _ = self.model(generated)"

    def box(title, sub, url, col):
        return (f'<a class="hop" href="{url}" target="_blank" style="--c:{col}"><b>{esc(title)}</b>'
                f'<span>{esc(sub)}</span></a><span class="harrow">→</span>')
    hops = (box(f"{caller}", line, site["url"], "#257de0")
            + box("Python: obj(...)", "looks up type(obj).__call__", h["call"]["url"], "#ee7fac")
            + box("nn.Module.__call__", f"= _wrapped_call_impl   ({h['call']['label']})", h["call"]["url"], "#ee7fac")
            + box("_wrapped_call_impl", "compiled? else → _call_impl", h["wrapped"]["url"], "#ee7fac")
            + box("_call_impl", "forward_call = self.forward", h["fc"]["url"], "#ee7fac")
            + box("no hooks → forward_call(*args)", h["ret"]["label"], h["ret"]["url"], "#ee7fac")
            + f'<a class="hop" href="{fwd["url"]}" target="_blank" style="--c:#008a17"><b>TransformerLanguageModel.forward</b>'
              f'<span>YOUR code ({esc(fwd["label"])})</span></a>')
    return f"""
<section class="explain" id="howcall">
  <h2>How does <code>self.model(x)</code> end up inside <code>forward()</code>?</h2>
  <div class="hops">{hops}</div>
  <div class="cols">
    <div>
      <h3>The rule</h3>
      <p><b>If the thing before <code>( … )</code> is an <code>nn.Module</code> object</b> (the model, a layer, <code>nn.Linear</code>,
      <code>nn.Dropout</code>, your loss…), Python calls <code>type(obj).__call__</code>. Every <code>nn.Module</code> inherits
      <code>__call__</code> from PyTorch, and it always ends in <code>self.forward(*args)</code>. Because <code>self</code> is
      <em>your</em> class, the lookup finds <em>your</em> <code>forward</code>. You never write <code>__call__</code>, and you should
      never call <code>.forward()</code> yourself: you would skip hooks, DataParallel and <code>torch.compile</code>.</p>
      <p><b>If it is a normal method</b> (<code>self._split_heads(Q)</code>, <code>model.generate(...)</code>,
      <code>create_causal_mask(...)</code>, <code>self._generate_tokens(...)</code>) it is an ordinary Python call: no hop.</p>
      <p>On this page every module call has a pink <span class="pill p-disp">⚡ module call</span> row with the hop inside it.
      The first one is shown fully expanded (4 steps); later ones show only the <code>__call__</code> step, and the <code>forward</code> row under it links to its real caller: <code>return forward_call(*args, **kwargs)</code> in <code>_call_impl</code>.</p>
    </div>
    <div>
      <h3>Hardware analogy</h3>
      <p>It is a <b>virtual-function call through a trampoline</b>. The call site always jumps to the same stub
      (<code>Module.__call__</code>, like a PLT entry / interrupt prologue), which does bookkeeping (hooks, compiled variant) and then
      does an <b>indirect jump</b> through a function pointer, <code>self.forward</code>, resolved from the object's class,
      like <code>call [vtable + offset]</code>. Same call instruction, different target per object type: that is why
      <code>self.q_proj(x)</code> lands in <code>nn.Linear.forward</code> while <code>layer(x)</code> lands in
      <code>TransformerDecoderLayer.forward</code>.</p>
      <p><b>Backward is not called like this.</b> During forward, every tensor op records a node in a graph. <code>loss.backward()</code>
      hands that graph to the C++ autograd engine, which runs each op's derivative kernel in reverse order. None of your classes
      has a <code>backward</code> method.</p>
    </div>
  </div>
</section>"""


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{{--ink:#191919;--ink2:#666;--grid:#e6e6e6;--bg:#fafafa}}
*{{box-sizing:border-box}} body{{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}}
header{{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--grid);padding:10px 22px}}
header h1{{font-size:19px;margin:0 0 2px}} header p{{margin:0;color:var(--ink2);font-size:13px}}
.bar{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px}}
.bar button,.bar input{{font:inherit;font-size:12.5px;padding:4px 10px;border:1px solid #d6d6d6;border-radius:8px;background:#fff;cursor:pointer}}
.bar input{{width:240px;cursor:text}} .bar label{{font-size:12.5px;color:var(--ink2)}}
.legend{{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}}
.pill{{font-size:11px;padding:1px 8px;border-radius:10px;border:1.5px solid var(--c);color:var(--ink)}}
.p-disp{{border-color:#ee7fac}}
nav.stages{{display:flex;gap:4px;flex-wrap:wrap;padding:12px 22px 0}}
nav.stages a{{text-decoration:none;color:var(--ink);font-size:12px;background:#fff;border:1px solid var(--grid);border-radius:8px;padding:5px 9px}}
nav.stages a:hover{{border-color:#257de0}} nav.stages span{{color:#bbb;align-self:center}}
main{{padding:8px 22px 80px;max-width:1500px}}
.explain{{background:#fff;border:1px solid var(--grid);border-radius:12px;padding:14px 18px;margin:14px 0}}
.explain h2{{font-size:16px;margin:0 0 10px}} .explain h3{{font-size:13.5px;margin:10px 0 4px}} .explain p{{margin:0 0 8px;font-size:13.5px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:22px}} @media(max-width:900px){{.cols{{grid-template-columns:1fr}}}}
.hops{{display:flex;flex-wrap:wrap;align-items:stretch;gap:4px}}
.hop{{display:flex;flex-direction:column;text-decoration:none;color:var(--ink);border:1.5px solid var(--c);border-left-width:5px;border-radius:8px;padding:6px 9px;background:#fff;max-width:230px}}
.hop b{{font-family:Menlo,Consolas,monospace;font-size:12px}} .hop span{{font-size:11.5px;color:var(--ink2);font-family:Menlo,Consolas,monospace}}
.hop:hover{{background:#f4f8ff}} .harrow{{align-self:center;color:#aaa;font-size:18px}}
code{{font-family:Menlo,Consolas,monospace;font-size:12.5px;background:#f1f1f1;padding:0 4px;border-radius:4px}}
.row{{position:relative;margin:3px 0}}
.line{{display:flex;align-items:center;gap:7px;flex-wrap:wrap;background:#fff;border:1px solid var(--grid);border-left:5px solid var(--c);
      border-radius:8px;padding:5px 9px;cursor:default}}
.row.k-disp>.line{{background:#fff7fa;border-style:dashed;border-left-style:solid}}
.row.k-op>.line{{background:#fffdf5}} .row.k-torch>.line{{background:#f7f7f7}} .row.k-ref>.line{{background:#f5f5f5;opacity:.85}}
.row.k-entry>.line{{background:#f5f2ff}} .row.k-out>.line{{background:#fff3f2}} .row.k-loop>.line{{background:#fff6ef}}
.row.k-note>.line{{background:#fff;font-weight:600}}
.line:hover{{box-shadow:0 2px 8px rgba(0,0,0,.12)}}
.tog{{width:14px;color:#888;cursor:pointer;user-select:none;font-size:12px}} .tog.leaf{{cursor:default;color:#ccc}}
.num{{font-size:10.5px;color:#fff;background:var(--c);border-radius:9px;padding:0 6px;min-width:22px;text-align:center}}
.kb{{font-size:10.5px;color:var(--ink2);border:1px solid var(--grid);border-radius:6px;padding:0 5px}}
.nm{{font-family:Menlo,Consolas,monospace;font-size:13px;font-weight:600;color:var(--ink);text-decoration:none}}
a.nm:hover{{color:#257de0;text-decoration:underline}}
.runs{{font-size:11.5px;color:#b4520f;background:#fff0e4;border-radius:6px;padding:0 6px}}
.warn{{font-size:11.5px;color:#a3242f;background:#fde9ea;border-radius:6px;padding:0 6px}}
.io{{font-size:11.5px;color:var(--ink2);font-family:Menlo,Consolas,monospace}}
.jump{{font-size:11.5px;color:#6a4ce2;text-decoration:none;border:1px solid #d9d0fb;border-radius:6px;padding:0 6px}}
.callrow{{display:flex;gap:8px;align-items:center;margin:2px 0 0 26px;flex-wrap:wrap}}
.site{{font-size:11.5px;text-decoration:none;color:#1858a8;background:#eef5fd;border:1px solid #cfe0f5;border-radius:6px;padding:0 7px;white-space:nowrap}}
.site.tsite{{color:#555;background:#f1f1f1;border-color:#ddd}}
.code{{font-family:Menlo,Consolas,monospace;font-size:11.5px;color:#444;text-decoration:none;white-space:pre;overflow:hidden;text-overflow:ellipsis;max-width:900px}}
.code:hover,.site:hover{{text-decoration:underline}}
.kids{{margin-left:22px;padding-left:10px;border-left:2px solid #e2e2e2}}
.kids.loopbox{{border:2px dashed #f47230;border-radius:10px;padding:4px 8px 6px 10px;margin:4px 0 6px 22px;background:#fffaf5}}
.row.closed>.kids{{display:none}} .row.closed>.line .tog{{transform:rotate(-90deg)}}
.hide-torch .row.k-torch,.hide-torch .row.k-disp>.kids>.row.k-torch{{display:none}}
.hit>.line{{outline:3px solid #f2a600}} .flash>.line{{animation:fl 1.2s}} @keyframes fl{{0%{{background:#ffe9a8}}}}
#card{{position:fixed;z-index:30;width:430px;max-width:calc(100vw - 20px);background:#fff;border:1px solid #ddd;border-radius:12px;
      box-shadow:0 10px 30px rgba(0,0,0,.18);padding:12px 14px;font-size:13px;display:none;pointer-events:none}}
#card h4{{margin:0 0 2px;font:600 13.5px Menlo,Consolas,monospace}} #card .k{{font-size:11px;color:var(--ink2);margin-bottom:6px}}
#card dl{{display:grid;grid-template-columns:96px 1fr;gap:4px 10px;margin:0}} #card dt{{color:var(--ink2)}} #card dd{{margin:0}}
#card .stack{{margin-top:8px;font-size:11.5px;color:var(--ink2);font-family:Menlo,Consolas,monospace}}
#card code{{font-size:11.5px;white-space:pre-wrap}}
</style></head><body>
<header>
  <h1>{title}</h1>
  <p>{subtitle}</p>
  <div class="bar">
    <button id="ex">Expand all</button><button id="co">Collapse all</button><button id="lv">Show 3 levels</button>
    <label><input type="checkbox" id="ht" style="width:auto"> hide PyTorch internals</label>
    <input id="q" placeholder="find a function / line (e.g. softmax, backward, encode)">
    <span id="qn" style="font-size:12px;color:#666"></span>
  </div>
  <div class="legend">{legend}</div>
</header>
<nav class="stages">{stages}</nav>
<main>
{explain}
<section class="how" style="font-size:13px;color:#444;margin:6px 0 12px">
<b>How to read a row:</b> the <b>name</b> is the function being called → click it to open its <b>definition</b>.
The blue <b>📞 file:line</b> chip and the code under it are the <b>exact line in the caller</b> that makes the call → click to open it.
Children are indented: everything inside a row is called <i>from</i> that row, in the order it runs. Orange dashed boxes are loops.
<b>Hover any row</b> for its summary, who called it, what it returns and the full call stack. Numbers (#) are execution order.
</section>
<div id="tree">
{tree}
</div>
</main>
<div id="card"></div>
<script>
const D = {data};
const card = document.getElementById('card');
function stackOf(i){{ const s=[]; let p=D[i].bypid; while(p!==null && p!==undefined){{ s.unshift('#'+p+' '+D[p].n); p=D[p].bypid; }} return s; }}
function esc(t){{ return (t||'').replace(/[&<>]/g, c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}}[c])); }}
document.querySelectorAll('.line').forEach(l => {{
  const i = +l.parentElement.dataset.i;
  l.addEventListener('mouseenter', () => {{
    const d = D[i]; let h = '<h4>#'+i+'  '+esc(d.n)+'</h4><div class="k">'+esc(d.k)+(d.d?' · defined in '+esc(d.d):'')+'</div><dl>';
    if (d.sum) h += '<dt>What it does</dt><dd>'+esc(d.sum)+'</dd>';
    h += '<dt>Called by</dt><dd>'+esc(d.by)+(d.s?'<br><code>'+esc(d.code)+'</code><br><span style="color:#666">'+esc(d.s)+'</span>':'')+'</dd>';
    if (d.io) h += '<dt>In → out</dt><dd>'+esc(d.io)+'</dd>';
    if (d.ret) h += '<dt>Returns → to</dt><dd>'+esc(d.ret)+'</dd>';
    if (d.runs) h += '<dt>Runs</dt><dd>'+esc(d.runs)+'</dd>';
    if (d.warn) h += '<dt>Note</dt><dd style="color:#a3242f">'+esc(d.warn)+'</dd>';
    h += '</dl><div class="stack">call stack: '+stackOf(i).map(esc).join(' → ')+'</div>';
    card.innerHTML = h; card.style.display='block';
  }});
  l.addEventListener('mousemove', e => {{
    const w = card.offsetWidth, hh = card.offsetHeight;
    let x = e.clientX + 18, y = e.clientY + 14;
    if (x + w > innerWidth - 8) x = e.clientX - w - 18;
    if (y + hh > innerHeight - 8) y = Math.max(8, innerHeight - hh - 8);
    card.style.left = x+'px'; card.style.top = y+'px';
  }});
  l.addEventListener('mouseleave', () => card.style.display='none');
}});
document.querySelectorAll('.tog:not(.leaf)').forEach(t => t.addEventListener('click', () => t.closest('.row').classList.toggle('closed')));
function openTo(el){{ let p = el.parentElement; while(p){{ if(p.classList && p.classList.contains('row')) p.classList.remove('closed'); p = p.parentElement; }} }}
function go(id){{ const el = document.getElementById(id); if(!el) return; openTo(el); el.scrollIntoView({{behavior:'smooth',block:'center'}});
  el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash'); }}
document.querySelectorAll('a.jump').forEach(a => a.addEventListener('click', e => {{ e.preventDefault(); go('r'+a.dataset.to); }}));
document.querySelectorAll('nav.stages a').forEach(a => a.addEventListener('click', e => {{ e.preventDefault(); go(a.dataset.target); }}));
const rows = [...document.querySelectorAll('.row')];
document.getElementById('ex').onclick = () => rows.forEach(r => r.classList.remove('closed'));
document.getElementById('co').onclick = () => rows.forEach(r => {{ if (r.querySelector('.kids')) r.classList.add('closed'); }});
document.getElementById('lv').onclick = () => rows.forEach(r => {{ let d=0,p=r.parentElement; while(p){{ if(p.classList&&p.classList.contains('kids')) d++; p=p.parentElement; }}
  r.classList.toggle('closed', d >= 2 && !!r.querySelector('.kids')); }});
document.getElementById('ht').onchange = e => document.getElementById('tree').classList.toggle('hide-torch', e.target.checked);
document.getElementById('q').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase(); rows.forEach(r => r.classList.remove('hit'));
  if (!q) {{ document.getElementById('qn').textContent=''; return; }}
  const hits = rows.filter(r => {{ const d = D[r.dataset.i]; return (d.n+' '+d.sum+' '+d.code+' '+d.d).toLowerCase().includes(q); }});
  hits.forEach(r => {{ r.classList.add('hit'); openTo(r); }});
  document.getElementById('qn').textContent = hits.length + ' match' + (hits.length===1?'':'es');
  if (hits[0]) hits[0].scrollIntoView({{behavior:'smooth', block:'center'}});
}});
if (location.hash) go(location.hash.slice(1));
</script></body></html>"""


def build(kind, root, stages, title, subtitle, fname):
    rows = flatten(root)
    first = {}
    for r in rows:
        if r["stage"] and r["stage"] not in first:
            first[r["stage"]] = r["id"]
    nav = '<span>→</span>'.join(f'<a href="#r{first[s]}" data-target="r{first[s]}">{esc(lbl)}</a>'
                                for s, lbl in stages if s in first)
    missing = [s for s, _ in stages if s not in first]
    if missing:
        ERRORS.append(f"{fname}: stages without a node: {missing}")
    legend = "".join(f'<span class="pill" style="--c:{c}">{esc(l)}</span>' for l, c in KIND.values())
    page = PAGE.format(title=esc(title), subtitle=subtitle, legend=legend, stages=nav, explain=explainer(kind),
                       tree=tree_html(rows), data=json.dumps(card_data(rows), ensure_ascii=False))
    (NOTES / fname).write_text(page, encoding="utf-8")
    calls = sum(1 for r in rows if r["s"])
    print(f"  wrote study_notes/{fname}  ({len(rows)} rows, {calls} call-site links)")
    return rows


def main():
    build("train", CD.TRAIN, STAGES_TRAIN, "Calling pipeline — TRAINING",
          "Every call from <code>python scripts/train_model.py</code> to <code>best_model.pt</code>, in execution order, "
          "with the exact calling line of each. (pre-norm branch shown; configs/tiny.yaml)",
          "calling_pipeline_train.html")
    build("infer", CD.INFER, STAGES_INFER, "Calling pipeline — INFERENCE",
          "Every call from the command you type to the generated text / JSON, in execution order, with the exact calling line of each.",
          "calling_pipeline_inference.html")
    if ERRORS:
        print(f"\n{len(ERRORS)} unresolved spec(s):")
        for e in ERRORS:
            print("  ERROR", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
