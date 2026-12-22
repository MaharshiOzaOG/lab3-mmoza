#!/usr/bin/env python3
r"""Builds one HTML page that lists every run of this project in time order, from the run label files.

Label files are plain text, added next to a run (nothing is renamed or replaced):
    <log name>.LABEL.txt   next to one log file             e.g. runs\base_quick.log.LABEL.txt
    RUN_LABEL.txt          inside a run or checkpoint folder e.g. checkpoints\base_quick\RUN_LABEL.txt
    DATA_LABEL.txt         inside a data folder              e.g. output\rag\DATA_LABEL.txt
A label holds one block per run. A block starts with "Run:" and has "Verdict: TAG - one line"
(TAG is one of the words in TAGS below), "When:", "What:", "Result:", "Because:", "Files:" and so on.
The page also lists logs, checkpoint folders and data folders that have no label yet.

Usage (from the project folder; a few seconds, CPU only, reads files and writes one page):
    .venv\Scripts\python.exe scripts\make_run_index.py
Writes ..\lab3-mmoza\docs_local\08_run_labels\run_labels.html (next to this project folder).
"""
import argparse
import datetime as dt
import html
import os
import re
import urllib.parse
from pathlib import Path

# verdict word -> (color, meaning). The first word(s) of "Verdict:" pick the color.
TAGS = {
    "OK":          ("#1a7f37", "real result, you can trust it"),
    "SHORTCUT":    ("#cf222e", "the score is real, but the model used a shortcut, not the skill"),
    "GUESSING":    ("#a40e26", "the model guessed from a hint instead of doing the task"),
    "BUGGY CODE":  ("#d1242f", "the code had bugs during this run, so its numbers can't be trusted"),
    "NO GAIN":     ("#b07800", "ran fine, but did not beat what it started from"),
    "OVERSTATED":  ("#8250df", "a summary that claims more than the numbers show"),
    "AUDIT":       ("#0969da", "a check of other runs: this is the evidence"),
    "DATA":        ("#57606a", "data that was made or downloaded"),
    "SMOKE TEST":  ("#8c959f", "a tiny run to see that the code works; the numbers mean nothing"),
    "STOPPED":     ("#9a6700", "stopped on purpose before the end"),
    "CRASHED":     ("#3d444d", "error or empty log, no result"),
    "BUG RUN":     ("#bc4c00", "ran with a known bug, kept to show the bug"),
    "SCRATCH":     ("#adb5bd", "helper test, scripts or a code copy; no model result"),
    "IN PROGRESS": ("#1b7c83", "still running"),
    "UNSORTED":    ("#6e7781", "label without a known verdict word"),
}
SYNONYMS = {"GOOD DATA": "DATA", "BUG IN THE CHECK": "CRASHED", "INVALID": "SHORTCUT", "FAILED": "CRASHED",
            "KILLED": "STOPPED", "VALID": "OK", "BUGGY": "BUGGY CODE"}
KEYS = ["Run", "Verdict", "When", "What", "Why", "Code", "Settings", "Data", "From", "Model", "Models", "Result",
        "Because", "Real", "Evidence", "Note", "Files"]
FIELD_RE = re.compile(r"^(\s*)(" + "|".join(KEYS) + r")\s*:\s?(.*)$")
SECTION_RE = re.compile(r"^([\w.\-\\]+\.(?:log|txt|json|jsonl|csv|pt|html))\s*$")
PATH_RE = re.compile(r"(M:\\[^\s;,()'\"]+|(?:runs|checkpoints|output|scripts|src|configs|submission|assets)"
                     r"\\[^\s;,()'\"]*|RESULTS\.html)")
LABEL_NAMES = ("RUN_LABEL.txt", "DATA_LABEL.txt")
RESULT_EXT = {".log", ".txt", ".json", ".csv"}


def read_text(p):
    b = p.read_bytes()
    if b[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return b.decode("utf-16")
    return b.decode("utf-8-sig", errors="replace")


def is_label(p):
    return p.name in LABEL_NAMES or p.name.endswith(".LABEL.txt")


def rel(root, p):
    return str(Path(p).relative_to(root)).replace("/", "\\")


def parse_label(text):
    blocks, cur, key = [], None, None
    for line in text.replace("\r", "").split("\n"):
        if not line.strip() or set(line.strip()) <= set("=-"):
            key = None
            continue
        m = FIELD_RE.match(line)
        if m:
            k, v = m.group(2), m.group(3).strip()
            if k == "Run":
                cur = {"Run": v}
                blocks.append(cur)
                key = "Run"
            elif cur is not None:
                cur[k] = (cur[k] + " " + v).strip() if k in cur else v
                key = k
            continue
        s = SECTION_RE.match(line)
        if s and not line[0].isspace():
            cur = {"Run": s.group(1), "_section": s.group(1)}
            blocks.append(cur)
            key = None
            continue
        if cur is not None and key and line[0].isspace():
            cur[key] += " " + line.strip()
        else:
            key = None
    return blocks


def tag_of(verdict):
    v = (verdict or "").strip().upper()
    for t in sorted(list(TAGS) + list(SYNONYMS), key=len, reverse=True):
        if v.startswith(t):
            return SYNONYMS.get(t, t)
    if not v or v.startswith("(") or "STILL RUNNING" in v or "AFTER THE RUN" in v:
        return "IN PROGRESS"
    return "UNSORTED"


def verdict_rest(verdict, tag):
    v = (verdict or "").strip()
    m = re.match(r"^[A-Z][A-Z \-]*?[.:]?\s*(?:-\s+|$|\.\s)", v)
    rest = v[m.end():] if m and v.upper().startswith(tuple([tag] + list(SYNONYMS))) else v
    return rest.strip() or v


def when_of(block, mtime, offset):
    w = block.get("When", "")
    m = re.search(r"(\d{4}-\d{2}-\d{2})\D{0,20}?(\d{1,2}:\d{2})", w)
    if m:
        return dt.datetime.strptime(m.group(1) + " " + m.group(2).zfill(5), "%Y-%m-%d %H:%M"), False
    m = re.search(r"(\d{4}-\d{2}-\d{2})", w)
    if m:
        return dt.datetime.strptime(m.group(1), "%Y-%m-%d"), False
    if mtime is None:
        return None, True
    t = dt.datetime.fromtimestamp(mtime) if offset is None else \
        dt.datetime.utcfromtimestamp(mtime) + dt.timedelta(hours=offset)
    return t.replace(second=0, microsecond=0), True


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(here), help="the project folder")
    ap.add_argument("--out", default=None, help="the HTML page to write")
    ap.add_argument("--display_root", default=None, help="folder path to show in the page footer")
    ap.add_argument("--utc_offset", type=float, default=None,
                    help="hours from UTC for file dates (leave out on the laptop: it uses the laptop's time)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    study = root.parent
    out = Path(a.out) if a.out else study / "lab3-mmoza" / "docs_local" / "08_run_labels" / "run_labels.html"
    out.parent.mkdir(parents=True, exist_ok=True)

    # 1. find and read every label file
    labels = []
    for top in ["runs", "checkpoints", "output", "."]:
        base = root / top
        if not base.exists():
            continue
        it = base.glob("*") if top == "." else base.rglob("*")
        for p in it:
            if p.is_file() and is_label(p) and ".venv" not in p.parts:
                labels.append(p)
    labels = sorted(set(labels))

    entries = []
    for lp in labels:
        text = read_text(lp)
        blocks = parse_label(text) or [{"Run": rel(root, lp), "Verdict": "", "Note": "(free-form label, open it)"}]
        for b in blocks:
            if lp.name.endswith(".LABEL.txt"):
                target = lp.with_name(lp.name[:-len(".LABEL.txt")])
            elif "_section" in b:
                target = lp.parent / b["_section"]
            else:
                target = lp.parent
            mt = target.stat().st_mtime if target.exists() else lp.stat().st_mtime
            when, guessed = when_of(b, mt, a.utc_offset)
            tag = tag_of(b.get("Verdict"))
            entries.append(dict(b=b, label=lp, target=target, when=when, guessed=guessed, tag=tag,
                                std=("_section" not in b and tag != "UNSORTED"), others=[]))

    # 2. merge: same run name, or a free-form section about a file that a standard block lists
    merged, by_name = [], {}
    for e in sorted(entries, key=lambda e: (not e["std"], str(e["label"]))):
        k = re.sub(r"\s+", " ", e["b"]["Run"].strip().lower())
        if k in by_name:
            by_name[k]["others"].append(e)
            continue
        if not e["std"]:
            tr = rel(root, e["target"]) if e["target"].exists() else None
            host = next((m for m in merged if tr and tr.lower() in m["b"].get("Files", "").lower()), None)
            if host:
                host["others"].append(e)
                continue
        by_name[k] = e
        merged.append(e)

    # 3. things with no label yet
    all_label_text = "\n".join(read_text(p) for p in labels).lower()
    label_dirs = {p.parent for p in labels if p.name in LABEL_NAMES}

    def covered(p):
        r = rel(root, p)
        if Path(str(p) + ".LABEL.txt").exists() or (p.is_dir() and any((p / n).exists() for n in LABEL_NAMES)):
            return True
        if r.lower() in all_label_text:
            return True
        parts = r.split("\\")
        for i in range(2, len(parts)):          # a parent folder like runs\reasoning_smoke\ named in a label
            folder = re.escape(("\\".join(parts[:i]) + "\\").lower())
            if re.search(folder + r"(?=[\s;,)]|$)", all_label_text):
                return True
        for d in label_dirs:                    # a folder label that names the file
            if d in p.parents and p.name.lower() in read_text(d / next(n for n in LABEL_NAMES if (d / n).exists())).lower():
                return True
        return False

    todo = []
    if (root / "runs").exists():
        for p in (root / "runs").rglob("*"):
            if p.is_file() and p.suffix.lower() in RESULT_EXT and not is_label(p) and not covered(p):
                todo.append(p)
    for top in ["checkpoints", "output"]:
        if (root / top).exists():
            for p in (root / top).iterdir():
                if p.is_dir() and p.name != "packed" and not covered(p):
                    todo.append(p)
    if (root / "output" / "packed").exists():
        todo += [p for p in (root / "output" / "packed").iterdir() if p.is_dir() and not covered(p)]
    if (root / "RESULTS.html").exists() and not covered(root / "RESULTS.html"):
        todo.append(root / "RESULTS.html")

    write_page(out, root, study, merged, todo, a.utc_offset, a.display_root or str(root))
    print(f"{len(labels)} label files, {len(merged)} runs on the page, {len(todo)} not labeled yet")
    print(f"wrote {out}")


def href(p, out):
    r = os.path.relpath(str(p), str(out.parent)).replace("\\", "/")
    return urllib.parse.quote(r)


def linkify(text, root, study, out):
    res, last = [], 0
    for m in PATH_RE.finditer(text):
        s = m.group(1).rstrip(".")
        res.append(html.escape(text[last:m.start()]))
        if s.lower().startswith("m:\\college\\study\\"):
            p = study / Path(*s[len("M:\\College\\Study\\"):].split("\\"))
        else:
            p = root / Path(*s.rstrip("\\").split("\\"))
        if p.exists() and p.suffix.lower() != ".pt":
            res.append(f'<a href="{href(p, out)}">{html.escape(s)}</a>')
        else:
            res.append(html.escape(s))
        res.append(html.escape(m.group(1)[len(s):]))
        last = m.end()
    res.append(html.escape(text[last:]))
    return "".join(res)


CSS = """
:root{--bg:#fbfaf7;--fg:#1f2328;--muted:#5b616b;--line:#e3e0d8;--card:#fff;--acc:#0b5cad}
@media all{:root{--bg:#16181c;--fg:#e6e6e3;--muted:#a0a4ab;--line:#2f333a;--card:#1d2026;--acc:#58a6ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15.5px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1060px;margin:0 auto;padding:36px 22px 80px}h1{font-size:28px;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 22px}
a{color:var(--acc)}h2{font-size:20px;margin:34px 0 10px}
.chip{display:inline-block;color:#fff;font-weight:700;font-size:11.5px;letter-spacing:.05em;padding:2px 9px;border-radius:99px;white-space:nowrap}
.legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:6px 18px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.legend div{font-size:14px;color:var(--muted);display:grid;grid-template-columns:104px 1fr;gap:8px;align-items:start}.legend .chip{text-align:center;margin-top:2px}
.counts{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 0}.counts span{font-size:14px}
.todo{border:2px solid #cf222e;border-radius:12px;padding:12px 16px;background:var(--card);margin-top:18px}.todo h3{margin:0 0 6px;color:#cf222e;font-size:16px}
.todo code{font:13px ui-monospace,Consolas,monospace}
.day{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px 16px;margin:10px 0}
.day b{font-size:15px}.bar{position:relative;height:46px;margin:10px 4px 0;border-top:2px solid var(--line)}
.tick{position:absolute;top:0;height:8px;border-left:1px solid var(--line);font-size:11px;color:var(--muted);padding-left:3px;transform:translateX(-1px)}
.tick span{position:absolute;top:8px;left:-12px;width:30px;text-align:center}
.dot{position:absolute;top:-9px;width:16px;height:16px;border-radius:50%;border:2px solid var(--card);transform:translateX(-8px);display:block}
.dot:hover{transform:translateX(-8px) scale(1.35)}
.run{background:var(--card);border:1px solid var(--line);border-left:6px solid var(--c);border-radius:10px;margin:8px 0;padding:0}
.run summary{list-style:none;cursor:pointer;display:grid;grid-template-columns:62px 118px 1fr;gap:10px;align-items:start;padding:10px 14px}
.run summary::-webkit-details-marker{display:none}.run .t{font:600 14px ui-monospace,Consolas,monospace;color:var(--muted);padding-top:1px}
.run .n{font-weight:650}.run .v{color:var(--muted);font-size:14.5px}.run .chip{background:var(--c);justify-self:start;margin-top:2px}
.run[open] summary{border-bottom:1px solid var(--line)}
.f{display:grid;grid-template-columns:96px 1fr;gap:4px 12px;padding:10px 16px 14px 86px;font-size:14.5px}
.f .k{color:var(--muted);font-weight:600}.f .x{min-width:0;overflow-wrap:anywhere}
.other{margin:0 16px 12px 86px;padding:8px 12px;border:1px dashed var(--line);border-radius:8px;font-size:14px}
.guess{color:var(--muted);font-weight:400}
footer{margin-top:36px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:14px}
code{font:13px ui-monospace,Consolas,monospace}
"""


def write_page(out, root, study, merged, todo, offset, display_root):
    dated = sorted([e for e in merged if e["when"]], key=lambda e: e["when"])
    undated = [e for e in merged if not e["when"]]
    built = dt.datetime.now() if offset is None else dt.datetime.utcnow() + dt.timedelta(hours=offset)
    H = []
    w = H.append
    w('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">')
    w("<title>Every run, in time order</title><style>" + CSS + "</style></head><body><main>")
    w("<h1>Every run, in time order</h1>")
    w(f'<p class="sub">Backup project <code>{html.escape(str(root.name))}</code>. Built from the label file next to each run '
      f'(nothing in the runs was renamed or changed). Times are laptop time (US Eastern). Built {built:%Y-%m-%d %H:%M}.</p>')
    w('<div class="legend">')
    for t, (c, mean) in TAGS.items():
        if t == "UNSORTED":
            continue
        w(f'<div><span class="chip" style="background:{c}">{t}</span>{html.escape(mean)}</div>')
    w("</div>")
    counts = {}
    for e in merged:
        counts[e["tag"]] = counts.get(e["tag"], 0) + 1
    w('<div class="counts">' + "".join(
        f'<span><span class="chip" style="background:{TAGS[t][0]}">{t}</span> {n}</span>'
        for t, n in sorted(counts.items(), key=lambda x: list(TAGS).index(x[0]))) + "</div>")
    if todo:
        w('<div class="todo"><h3>Not labeled yet (' + str(len(todo)) + ")</h3>")
        w("<div>Logs, checkpoint folders and data folders that no label talks about. Running jobs show up here until they get a label.</div><ul>")
        for p in sorted(todo, key=lambda p: p.stat().st_mtime):
            t = dt.datetime.fromtimestamp(p.stat().st_mtime) if offset is None else \
                dt.datetime.utcfromtimestamp(p.stat().st_mtime) + dt.timedelta(hours=offset)
            w(f'<li><code><a href="{href(p, out)}">{html.escape(rel(root, p))}</a></code> <span class="guess">({t:%Y-%m-%d %H:%M})</span></li>')
        w("</ul></div>")

    days = {}
    for e in dated:
        days.setdefault(e["when"].date(), []).append(e)
    w("<h2>Day by day</h2>")
    ids = {id(e): f"run{i}" for i, e in enumerate(dated + undated)}
    for d, es in days.items():
        w(f'<div class="day"><b>{d:%A %d %B %Y}</b> &nbsp;<span class="guess">{len(es)} runs. Each dot is a run: hover for its name, click to jump.</span><div class="bar">')
        for h in range(0, 25, 3):
            w(f'<div class="tick" style="left:{h / 24 * 100:.2f}%"><span>{h:02d}</span></div>')
        for e in es:
            x = (e["when"].hour * 60 + e["when"].minute) / 1440 * 100
            title = html.escape(f'{e["when"]:%H:%M}  {e["tag"]}  {e["b"]["Run"]}')
            w(f'<a class="dot" href="#{ids[id(e)]}" title="{title}" style="left:{x:.2f}%;background:{TAGS[e["tag"]][0]}"></a>')
        w("</div></div>")

    def entry(e):
        b, c = e["b"], TAGS[e["tag"]][0]
        t = f'{e["when"]:%H:%M}' if e["when"] else "--:--"
        if e["guessed"] and e["when"]:
            t = f'<span title="from the file date">~{t}</span>'
        w(f'<details class="run" id="{ids[id(e)]}" style="--c:{c}"><summary><span class="t">{t}</span>'
          f'<span class="chip">{e["tag"]}</span><span><span class="n">{html.escape(b["Run"])}</span><br>'
          f'<span class="v">{html.escape(verdict_rest(b.get("Verdict", ""), e["tag"]))}</span></span></summary><div class="f">')
        for k in KEYS[2:]:
            if b.get(k):
                name = {"Because": "Why this verdict", "Real": "What was real", "From": "Started from"}.get(k, k)
                w(f'<div class="k">{name}</div><div class="x">{linkify(b[k], root, study, out)}</div>')
        labs = [e] + e["others"]
        w('<div class="k">Label</div><div class="x">' + "<br>".join(
            f'<a href="{href(x["label"], out)}">{html.escape(rel(root, x["label"]))}</a>' for x in
            sorted({str(x["label"]): x for x in labs}.values(), key=lambda x: str(x["label"]))) + "</div></div>")
        for o in e["others"]:
            ob = o["b"]
            if "_section" not in ob and ob.get("Verdict") == b.get("Verdict"):
                continue
            w(f'<div class="other"><b>Also in {html.escape(rel(root, o["label"]))}</b>')
            for k in KEYS[1:]:
                if ob.get(k):
                    w(f"<div><b>{k}:</b> {linkify(ob[k], root, study, out)}</div>")
            w("</div>")
        w("</details>")

    for d, es in days.items():
        w(f"<h2>{d:%A %d %B %Y}</h2>")
        for e in es:
            entry(e)
    if undated:
        w("<h2>No date</h2>")
        for e in undated:
            entry(e)
    w(f'<footer>Rebuild this page after adding labels (a few seconds):<br><code>cd {html.escape(display_root)}</code><br>'
      f'<code>.venv\\Scripts\\python.exe scripts\\make_run_index.py</code><br>'
      'Rule: every run gets a label file saying what it was, why, the result and the verdict. '
      'Old runs are never renamed, moved or edited.</footer>')
    w("</main></body></html>")
    out.write_text("\n".join(H), encoding="utf-8")


if __name__ == "__main__":
    main()
