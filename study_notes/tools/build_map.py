#!/usr/bin/env python3
"""
Build the clickable pipeline map from pipeline_data.py.

Outputs
  study_notes/pipeline_map.html          interactive: hover = card, click = open code on GitHub
  study_notes/figures/00_pipeline_map.png   static picture for README (needs playwright)
  study_notes/README.md                  the table between <!-- MAP-TABLE:START/END --> is regenerated

Run from the repo root:
    python study_notes/tools/build_map.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import links  # noqa: E402
from pipeline_data import BANDS, EDGES, GROUPS, NO_CHAIN, NODES  # noqa: E402

ROOT = links.ROOT
NOTES = ROOT / "study_notes"
DOC_URL = "https://github.com/MaharshiOzaOG/lab3-mmoza/blob/main/study_notes/"

KIND_STYLE = {
    #          fill       accent     label
    "script": ("#f1edfd", "#6a4ce2", "entry-point script"),
    "fn":     ("#eaf3fd", "#257de0", "function / method"),
    "module": ("#e6f7f2", "#00a383", "nn.Module (has weights / buffers)"),
    "data":   ("#fff4dc", "#d99500", "tensor / batch flowing"),
    "file":   ("#fdeee5", "#f47230", "file on disk"),
    "todo":   ("#f4f4f4", "#9a9a9a", "not implemented (TODO)"),
}

# ---------------------------------------------------------------- geometry
CHAR_W_LABEL = 7.75
CHAR_W_SUB = 6.1
MAX_LABEL_CH = 30
MAX_SUB_CH = 32
PAD_X = 14
LINE_LABEL = 17
LINE_SUB = 14.5
GAP_X = 34
ROW_GAP = 62
BAND_TITLE_H = 40
BAND_GAP = 34
MARGIN = 30


def wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [""]


JUMP_DX = 430


def is_jump(a, b, style):
    """Far-apart boxes in different lanes get a pill instead of a line."""
    if style == "jump":
        return True
    if a["band"] == b["band"]:
        return False
    if abs(band_index(a) - band_index(b)) > 1:
        return True
    return abs((a["x"] + a["w"] / 2) - (b["x"] + b["w"] / 2)) > JUMP_DX


def layout():
    sha = links.code_sha()
    num = 0
    for band in BANDS:
        for row in band["rows"]:
            for nid in row:
                num += 1
                n = NODES[nid]
                n["id"] = nid
                n["num"] = num
                n["label_lines"] = wrap(n["label"], MAX_LABEL_CH)
                n["sub_lines"] = wrap(n.get("sub", ""), MAX_SUB_CH) if n.get("sub") else []
                w_label = max(len(s) for s in n["label_lines"]) * CHAR_W_LABEL
                w_sub = max([len(s) for s in n["sub_lines"]] or [0]) * CHAR_W_SUB
                n["w"] = max(w_label, w_sub) + 2 * PAD_X + 26
                n["h"] = 16 + LINE_LABEL * len(n["label_lines"]) + LINE_SUB * len(n["sub_lines"]) + 10
                n["url"] = links.to_url(sha, n["spec"])
                n["where"] = links.resolve(n["spec"])
                n["band"] = band["id"]
    extra = {}
    for _ in range(2):
        width, height, band_boxes = place(extra)
        extra = {}
        for a_id, b_id, label, style in collect_edges():
            if is_jump(NODES[a_id], NODES[b_id], style):
                r = NODES[a_id]["row"]
                extra.setdefault(r, {}).setdefault(a_id, 0)
                extra[r][a_id] += 1
        extra = {r: max(v.values()) * 22 + 6 for r, v in extra.items()}
    return sha, width, height, band_boxes


def place(extra):
    y = MARGIN
    width = 0
    band_boxes = []
    for band in BANDS:
        for r, row in enumerate(band["rows"]):
            for c, nid in enumerate(row):
                NODES[nid]["row"], NODES[nid]["col"] = (band["id"], r), c
    for band in BANDS:
        top = y
        y += BAND_TITLE_H
        for r, row in enumerate(band["rows"]):
            x = MARGIN + 16
            h = max(NODES[nid]["h"] for nid in row)
            for c, nid in enumerate(row):
                n = NODES[nid]
                n["x"], n["y"] = x, y + (h - n["h"]) / 2
                x += n["w"] + GAP_X
            width = max(width, x)
            y += h + extra.get((band["id"], r), 0) + (ROW_GAP if r < len(band["rows"]) - 1 else 26)
        band_boxes.append((band, top, y))
        y += BAND_GAP
    return width + MARGIN, y + MARGIN - BAND_GAP, band_boxes


def anchor(n, side):
    x, y, w, h = n["x"], n["y"], n["w"], n["h"]
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y), "b": (x + w / 2, y + h)}[side]


def band_index(n):
    return [b["id"] for b in BANDS].index(n["band"])


def edge_path(a, b):
    """Return (svg path d, label position)."""
    same_row = a["row"] == b["row"]
    if same_row and b["col"] == a["col"] + 1:
        (x1, y1), (x2, y2) = anchor(a, "r"), anchor(b, "l")
        return f"M{x1:.1f},{y1:.1f} L{x2 - 2:.1f},{y2:.1f}", ((x1 + x2) / 2, y1 - 7)
    if same_row:
        (x1, y1), (x2, y2) = anchor(a, "t"), anchor(b, "t")
        lift = 26
        return (f"M{x1:.1f},{y1:.1f} C{x1:.1f},{y1 - lift:.1f} {x2:.1f},{y2 - lift:.1f} {x2:.1f},{y2 - 2:.1f}",
                ((x1 + x2) / 2, min(y1, y2) - lift + 2))
    if b["y"] > a["y"]:
        (x1, y1), (x2, y2) = anchor(a, "b"), anchor(b, "t")
        lane = _lane(y2)
        my = y2 - 14 - lane * 9
        return (f"M{x1:.1f},{y1:.1f} V{my:.1f} H{x2:.1f} V{y2 - 2:.1f}", ((x1 + x2) / 2, my - 4))
    (x1, y1), (x2, y2) = anchor(a, "t"), anchor(b, "b")
    lane = _lane(y1)
    my = y1 - 14 - lane * 9
    return (f"M{x1:.1f},{y1:.1f} V{my:.1f} H{x2:.1f} V{y2 + 2:.1f}", ((x1 + x2) / 2, my - 4))


_LANES = {}


def _lane(y_key):
    """Each horizontal channel above a row gets its own offset so elbows do not overlap."""
    k = round(y_key)
    _LANES[k] = _LANES.get(k, -1) + 1
    return _LANES[k]


def collect_edges():
    out = []
    for band in BANDS:
        for row in band["rows"]:
            for a, b in zip(row, row[1:]):
                if (a, b) not in NO_CHAIN:
                    out.append((a, b, "", "flow"))
    out += EDGES
    return out


def esc(s):
    return html.escape(str(s), quote=True)


def build_svg(width, height, band_boxes):
    parts = [f'<svg id="map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
             f'width="{width:.0f}" height="{height:.0f}" font-family="Inter, -apple-system, Segoe UI, sans-serif">']
    parts.append("""<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="#8a8a8a"/></marker>
<marker id="arrc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="#6a4ce2"/></marker>
</defs>""")
    parts.append(f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>')
    # bands
    for band, top, bottom in band_boxes:
        parts.append(f'<rect x="{MARGIN - 8}" y="{top}" width="{width - 2 * MARGIN + 16:.0f}" height="{bottom - top:.0f}" '
                     f'rx="14" fill="#fafafa" stroke="#e6e6e6"/>')
        parts.append(f'<a href="{DOC_URL}{band["page"]}" target="_blank"><text x="{MARGIN + 10}" y="{top + 26}" '
                     f'font-size="15" font-weight="700" fill="#191919">{esc(band["title"])}</text></a>')
    # groups
    for gi, (label, ids) in enumerate(GROUPS):
        nodes = [NODES[i] for i in ids]
        pad = 20 if gi == 0 else 9
        x0 = min(n["x"] for n in nodes) - pad
        y0 = min(n["y"] for n in nodes) - pad - (14 if gi else 0)
        x1 = max(n["x"] + n["w"] for n in nodes) + pad
        y1 = max(n["y"] + n["h"] for n in nodes) + pad + (16 if gi == 0 else 0)
        stroke = "#00a383" if gi == 0 else "#9ccbbd"
        parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" rx="12" '
                     f'fill="none" stroke="{stroke}" stroke-dasharray="{"0" if gi == 0 else "5 4"}" stroke-width="1.4"/>')
        ly = (y1 - 6) if gi == 0 else (y0 + 12)
        parts.append(f'<text x="{x0 + 12:.1f}" y="{ly:.1f}" font-size="11.5" font-weight="600" fill="#00806a">{esc(label)}</text>')
    # edges
    jumps = {}
    for a_id, b_id, label, style in collect_edges():
        a, b = NODES[a_id], NODES[b_id]
        if is_jump(a, b, style):
            jumps.setdefault(a_id, []).append((b_id, label))
            continue
        d, (lx, ly) = edge_path(a, b)
        if style == "call":
            parts.append(f'<path class="e" data-a="{a_id}" data-b="{b_id}" d="{d}" fill="none" stroke="#6a4ce2" '
                         f'stroke-width="1.4" stroke-dasharray="5 4" marker-end="url(#arrc)"/>')
        else:
            parts.append(f'<path class="e" data-a="{a_id}" data-b="{b_id}" d="{d}" fill="none" stroke="#8a8a8a" '
                         f'stroke-width="1.5" marker-end="url(#arr)"/>')
        if label:
            parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="10.5" fill="#666" text-anchor="middle" '
                         f'paint-order="stroke" stroke="#fafafa" stroke-width="4">{esc(label)}</text>')
    # nodes
    for nid, n in NODES.items():
        fill, accent, _ = KIND_STYLE[n["kind"]]
        x, y, w, h = n["x"], n["y"], n["w"], n["h"]
        parts.append(f'<a class="n" id="n-{nid}" data-id="{nid}" href="{esc(n["url"])}" target="_blank">')
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9" fill="{fill}" '
                     f'stroke="{accent}" stroke-width="1.3"/>')
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="5" height="{h:.1f}" rx="2.5" fill="{accent}"/>')
        # number badge
        parts.append(f'<circle cx="{x + w - 13:.1f}" cy="{y + 13:.1f}" r="10" fill="{accent}"/>')
        parts.append(f'<text x="{x + w - 13:.1f}" y="{y + 17:.1f}" font-size="10.5" font-weight="700" fill="#fff" '
                     f'text-anchor="middle">{n["num"]}</text>')
        ty = y + 8 + LINE_LABEL
        for line in n["label_lines"]:
            parts.append(f'<text x="{x + PAD_X:.1f}" y="{ty:.1f}" font-size="12.6" font-weight="650" fill="#191919" '
                         f'font-family="DejaVu Sans Mono, Menlo, Consolas, monospace">{esc(line)}</text>')
            ty += LINE_LABEL
        for line in n["sub_lines"]:
            parts.append(f'<text x="{x + PAD_X:.1f}" y="{ty - 2:.1f}" font-size="11" fill="#666">{esc(line)}</text>')
            ty += LINE_SUB
        parts.append("</a>")
        # jump pills (edges to far-away bands)
        for k, (b_id, label) in enumerate(jumps.get(nid, [])):
            b = NODES[b_id]
            txt = f"→ #{b['num']} {b['label']}" + (f"  ({label})" if label else "")
            pw = len(txt) * 6.2 + 16
            py = y + h + 6 + k * 22
            parts.append(f'<a class="jump" data-target="{b_id}" href="#n-{b_id}">'
                         f'<rect x="{x:.1f}" y="{py:.1f}" width="{pw:.1f}" height="18" rx="9" fill="#efeafd" stroke="#6a4ce2"/>'
                         f'<text x="{x + 8:.1f}" y="{py + 12.8:.1f}" font-size="10.5" fill="#4b33b0">{esc(txt)}</text></a>')
    parts.append("</svg>")
    return "\n".join(parts)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lab 3 — decoder-only LLM: clickable pipeline map</title>
<style>
  :root { --ink:#191919; --ink2:#666; --line:#e6e6e6; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: Inter, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:#fff; }
  header { position:sticky; top:0; z-index:5; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line);
           padding:12px 20px; display:flex; gap:18px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:17px; margin:0; }
  header .hint { color:var(--ink2); font-size:13px; }
  header input { padding:7px 10px; border:1px solid #ccc; border-radius:8px; font-size:13px; width:240px; }
  .legend { display:flex; gap:12px; flex-wrap:wrap; font-size:12px; color:var(--ink2); }
  .legend span { display:inline-flex; align-items:center; gap:5px; }
  .legend i { width:12px; height:12px; border-radius:3px; display:inline-block; border:1.5px solid; }
  #wrap { overflow:auto; padding:10px; }
  svg a.n { cursor:pointer; }
  svg a.n:hover rect:first-child, svg a.n.hl rect:first-child { stroke-width:3; filter: drop-shadow(0 2px 6px rgba(0,0,0,.18)); }
  svg.dim a.n:not(.hl) { opacity:.25; }
  svg.dim path.e:not(.hl) { opacity:.12; }
  svg path.e.hl { stroke-width:3 !important; }
  #card { position:fixed; right:18px; bottom:18px; width:420px; max-width:calc(100vw - 36px); background:#fff;
          border:1px solid var(--line); border-radius:14px; box-shadow:0 10px 30px rgba(0,0,0,.14); padding:14px 16px;
          font-size:13px; line-height:1.45; display:none; z-index:10; }
  #card h2 { font-size:14.5px; margin:0 0 2px; font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; }
  #card .where { color:var(--ink2); font-size:12px; margin-bottom:8px; font-family: Menlo, Consolas, monospace; }
  #card dl { margin:0; display:grid; grid-template-columns: 92px 1fr; gap:5px 10px; }
  #card dt { color:var(--ink2); }
  #card dd { margin:0; }
  #card .links { margin-top:10px; display:flex; gap:10px; }
  #card .links a { font-size:12.5px; text-decoration:none; padding:5px 10px; border-radius:8px; border:1px solid #cfdff5; color:#1858a8; background:#f2f7fd; }
  #card .x { position:absolute; right:10px; top:8px; cursor:pointer; color:#999; font-size:16px; }
</style></head><body>
<header>
  <h1>Lab 3 · decoder-only LLM — pipeline map</h1>
  <span class="hint">Hover a box = what it does · Click a box = open the exact code lines on GitHub · Purple pill = jump to another lane</span>
  <input id="q" placeholder="find a box (e.g. softmax, collate, lm_head)…">
  <div class="legend">__LEGEND__</div>
</header>
<div id="wrap">__SVG__</div>
<div id="card"><span class="x" onclick="hide(true)">×</span><h2 id="c-t"></h2><div class="where" id="c-w"></div>
<dl><dt>What it does</dt><dd id="c-what"></dd><dt>Called by</dt><dd id="c-by"></dd><dt>Returns → to</dt><dd id="c-ret"></dd></dl>
<div class="links"><a id="c-code" target="_blank">Open code ↗</a><a id="c-doc" target="_blank">Read explanation →</a></div></div>
<script>
const DATA = __DATA__;
const svg = document.getElementById('map');
const card = document.getElementById('card');
let pinned = null;
function edgesOf(id){ return [...svg.querySelectorAll('path.e')].filter(p => p.dataset.a===id || p.dataset.b===id); }
function show(id){
  const d = DATA[id]; if(!d) return;
  document.getElementById('c-t').textContent = '#' + d.num + '  ' + d.label;
  document.getElementById('c-w').textContent = d.where;
  document.getElementById('c-what').textContent = d.what;
  document.getElementById('c-by').textContent = d.called_by;
  document.getElementById('c-ret').textContent = d.returns;
  document.getElementById('c-code').href = d.url;
  document.getElementById('c-doc').href = d.doc;
  card.style.display = 'block';
  svg.querySelectorAll('.hl').forEach(e => e.classList.remove('hl'));
  svg.classList.add('dim');
  document.getElementById('n-'+id).classList.add('hl');
  edgesOf(id).forEach(p => { p.classList.add('hl');
    document.getElementById('n-'+p.dataset.a).classList.add('hl'); document.getElementById('n-'+p.dataset.b).classList.add('hl'); });
}
function hide(force){ if(pinned && !force) { show(pinned); return; } if(force) pinned=null;
  card.style.display='none'; svg.classList.remove('dim'); svg.querySelectorAll('.hl').forEach(e => e.classList.remove('hl')); }
svg.querySelectorAll('a.n').forEach(a => {
  a.addEventListener('mouseenter', () => show(a.dataset.id));
  a.addEventListener('mouseleave', () => hide(false));
});
svg.querySelectorAll('a.jump').forEach(a => a.addEventListener('click', ev => {
  ev.preventDefault(); const t = a.dataset.target; pinned = t; show(t);
  document.getElementById('n-'+t).scrollIntoView({behavior:'smooth', block:'center', inline:'center'});
}));
document.getElementById('q').addEventListener('input', ev => {
  const q = ev.target.value.trim().toLowerCase();
  svg.querySelectorAll('.hl').forEach(e => e.classList.remove('hl'));
  if(!q){ svg.classList.remove('dim'); return; }
  svg.classList.add('dim');
  let first = null;
  for (const [id, d] of Object.entries(DATA)) {
    if ((d.label + ' ' + d.sub + ' ' + d.what + ' ' + d.where).toLowerCase().includes(q)) {
      document.getElementById('n-'+id).classList.add('hl'); first = first || id; }
  }
  if (first) document.getElementById('n-'+first).scrollIntoView({behavior:'smooth', block:'center', inline:'center'});
});
</script></body></html>
"""


def where_str(n):
    path, a, b = n["where"]
    if a is None:
        return path
    return f"{path}:{a}" if a == b else f"{path}:{a}-{b}"


def build_html(svg):
    legend = "".join(f'<span><i style="background:{f};border-color:{a}"></i>{esc(lbl)}</span>'
                     for f, a, lbl in KIND_STYLE.values())
    legend += '<span><svg width="34" height="10"><path d="M0,5 L34,5" stroke="#8a8a8a" stroke-width="1.5"/></svg>data flows</span>'
    legend += '<span><svg width="34" height="10"><path d="M0,5 L34,5" stroke="#6a4ce2" stroke-width="1.5" stroke-dasharray="5 4"/></svg>calls</span>'
    data = {nid: dict(num=n["num"], label=n["label"], sub=n.get("sub", ""), what=n["what"], called_by=n["called_by"],
                      returns=n["returns"], url=n["url"], doc=DOC_URL + n["doc"], where=where_str(n))
            for nid, n in NODES.items()}
    return (HTML_TEMPLATE.replace("__LEGEND__", legend).replace("__SVG__", svg)
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))


def build_table():
    lines = []
    for band in BANDS:
        lines.append(f"\n#### {band['title']}\n")
        lines.append("| # | Box on the map | What it does | Code | Explained in |")
        lines.append("|---:|---|---|---|---|")
        for row in band["rows"]:
            for nid in row:
                n = NODES[nid]
                page, anc = n["doc"].split("#")
                what = n["what"].replace("|", "\\|")
                lines.append(f"| **{n['num']}** | `{n['label'].replace('|', '/')}` | {what} | "
                             f"[`{where_str(n).split('/')[-1]}` ↗]({n['url']} \"{n['spec']}\") | "
                             f"[{page.split('_', 1)[0]} →]({page}#{anc}) |")
    return "\n".join(lines) + "\n"


def check_anchors():
    missing = []
    for nid, n in NODES.items():
        page, anc = n["doc"].split("#")
        p = NOTES / page
        if not p.exists() or f'<a id="{anc}"></a>' not in p.read_text(encoding="utf-8"):
            missing.append(f"{n['doc']}  (node {nid})")
    return missing


def screenshot(page_html: Path, out_png: Path, width: int, height: int):
    """Uses the Node.js playwright (pre-installed here); falls back to python playwright."""
    import shutil
    import subprocess
    js = (
        "const { chromium } = require('playwright');"
        "(async () => { const b = await chromium.launch();"
        f"const p = await b.newPage({{viewport: {{width: {width}, height: {height}}}, deviceScaleFactor: 1.6}});"
        f"await p.goto({json.dumps(page_html.as_uri())});"
        f"await p.locator('svg').first().screenshot({{path: {json.dumps(str(out_png))}}});"
        "await b.close(); })();"
    )
    if shutil.which("node"):
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  wrote {out_png.relative_to(ROOT)}")
            return
        print("  node playwright failed:", r.stderr[:300])
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  playwright not available: skipped PNG")
        return
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1.6)
        page.goto(page_html.as_uri())
        page.locator("svg").first.screenshot(path=str(out_png))
        browser.close()
    print(f"  wrote {out_png.relative_to(ROOT)}")


def main():
    sha, width, height, band_boxes = layout()
    svg = build_svg(width, height, band_boxes)
    out_html = NOTES / "pipeline_map.html"
    out_html.write_text(build_html(svg), encoding="utf-8")
    print(f"  wrote {out_html.relative_to(ROOT)}  ({len(NODES)} boxes, canvas {width:.0f}×{height:.0f}, sha {sha[:8]})")
    tmp = NOTES / "tools" / "_svg_only.html"
    tmp.write_text("<html><body style='margin:0'>" + svg + "</body></html>", encoding="utf-8")
    screenshot(tmp, NOTES / "figures" / "00_pipeline_map.png", int(width) + 40, int(height) + 40)
    tmp.unlink()
    readme = NOTES / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        new = re.sub(r"(<!-- MAP-TABLE:START -->)(.*?)(<!-- MAP-TABLE:END -->)",
                     lambda m: m.group(1) + "\n" + build_table() + "\n" + m.group(3), text, flags=re.S)
        readme.write_text(new, encoding="utf-8")
        print("  refreshed the box table in README.md")
    missing = check_anchors()
    if missing:
        print(f"  WARNING: {len(missing)} card anchors not found in the docs:")
        for m in missing:
            print("    ", m)


if __name__ == "__main__":
    main()
