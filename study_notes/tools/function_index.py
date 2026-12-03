#!/usr/bin/env python3
"""
Generate study_notes/10_function_index.md: EVERY function and class in src/, scripts/
and submission/standalone_inference.py, with

  * a link to its exact lines (spec resolved by links.py)
  * the first line of its docstring
  * where its name is referenced from (who calls / imports / tests it)
  * a status flag: implemented, or still has `None  # STUDENT TODO` / `pass  # STUDENT TODO`

Run from the repo root (then run links.py to fill the URLs):
    python study_notes/tools/function_index.py && python study_notes/tools/links.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import links  # noqa: E402
from pipeline_data import NODES  # noqa: E402

ROOT = links.ROOT
SCAN = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), ROOT / "submission/standalone_inference.py"])
SCAN = [p for p in SCAN if "__pycache__" not in p.parts and p.name != "__init__.py"]
REF_SCAN = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py"),
                   ROOT / "submission/standalone_inference.py"])
REF_SCAN = [p for p in REF_SCAN if "__pycache__" not in p.parts]

TODO_RE = re.compile(r"=\s*None\s*#\s*STUDENT TODO|^\s*pass\s*#\s*STUDENT TODO|None, None\s*#\s*STUDENT TODO")
SKIP_NAMES = {"__init__", "forward", "__len__", "__getitem__", "__iter__", "__repr__", "extra_repr",
              "step", "get_lr", "state_dict", "load_state_dict", "train", "encode", "decode", "save", "load",
              "main", "generate", "update", "compute", "get", "reset"}

# which pipeline-map box documents this symbol (spec prefix -> node)
NODE_BY_SPEC = {}
for nid, n in NODES.items():
    NODE_BY_SPEC.setdefault(n["spec"].split("@")[0], (nid, n))


def defs(path: Path):
    rel = path.relative_to(ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines = path.read_text(encoding="utf-8").splitlines()

    def visit(node, prefix="", depth=0):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.ClassDef)):
                qual = prefix + ch.name
                if depth <= 1:
                    doc = (ast.get_docstring(ch) or "").strip().splitlines()
                    body = lines[ch.lineno - 1: ch.end_lineno]
                    todos = sum(1 for ln in body if TODO_RE.search(ln))
                    if isinstance(ch, ast.ClassDef):
                        todos = 0  # counted on the methods
                    yield dict(path=rel, qual=qual, name=ch.name, kind="class" if isinstance(ch, ast.ClassDef) else "def",
                               start=ch.lineno, end=ch.end_lineno, doc=doc[0] if doc else "", todos=todos)
                if isinstance(ch, ast.ClassDef):
                    yield from visit(ch, qual + ".", depth + 1)
    yield from visit(tree)


def references(name: str, own_path: str):
    if name in SKIP_NAMES or name.startswith("_") and name not in {"_split_heads", "_combine_heads",
                                                                      "_generate_tokens", "_top_k_filtering",
                                                                      "_top_p_filtering", "_init_weights",
                                                                      "_load_and_tokenize", "_sync_from_tokenizer",
                                                                      "_tokenize_word", "_find_token_id"}:
        return None
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    hits = []
    for p in REF_SCAN:
        rel = p.relative_to(ROOT).as_posix()
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            s = ln.strip()
            if not pat.search(ln) or s.startswith("#") or s.startswith(("def ", "class ")) and rel == own_path:
                continue
            if rel.endswith("__init__.py"):
                continue
            hits.append((rel, i))
    return hits


def main():
    sha = links.code_sha()
    out = []
    out.append("# 10 · Function index: every function and class in Lab 3\n")
    out.append("> [!NOTE]\n> **Auto-generated** by [`tools/function_index.py`](tools/function_index.py) — "
               "do not hand-edit; re-run it after the code changes.\n>\n"
               "> **Columns:** `Lines ↗` opens the exact code. *Referenced from* = every other line in `src/`, `scripts/`, "
               "`tests/`, `submission/` that mentions the name (calls, imports, tests). "
               "**Status:** ✅ implemented · 🟧 *n* = *n* lines are still `None / pass  # STUDENT TODO` (often only an optional branch such as GQA, RMSNorm, RoPE — the baseline path can still work) · "
               "📍 = has a box on the [pipeline map](README.md#the-map).\n")
    out.append("[← back to README](README.md)\n")
    by_file = {}
    for p in SCAN:
        by_file[p.relative_to(ROOT).as_posix()] = list(defs(p))
    total = sum(len(v) for v in by_file.values())
    todo_count = sum(1 for v in by_file.values() for d in v if d["todos"])
    out.append(f"**{total} definitions in {len(by_file)} files · {todo_count} still contain unimplemented TODOs.**\n")
    # file list
    out.append("| File | Definitions |\n|---|---:|")
    for f, ds in by_file.items():
        anchor = re.sub(r"[^a-z0-9]+", "-", f.lower()).strip("-")
        out.append(f"| [`{f}`](#{anchor}) | {len(ds)} |")
    out.append("")
    for f, ds in by_file.items():
        anchor = re.sub(r"[^a-z0-9]+", "-", f.lower()).strip("-")
        out.append(f'<a id="{anchor}"></a>\n\n### `{f}`\n')
        out.append("| Status | Definition | Lines | What it says it does | Referenced from |")
        out.append("|:---:|---|---|---|---|")
        for d in ds:
            spec = f"{d['path']}::{d['qual']}"
            url = links.to_url(sha, spec)
            status = f"🟧 {d['todos']}" if d["todos"] else "✅"
            node = NODE_BY_SPEC.get(spec)
            if node:
                status += f" [📍#{node[1].get('num', '')}]({node[1]['doc']})"
            refs = references(d["name"], d["path"])
            if refs is None:
                ref_txt = "*(generic name — see the class / map)*"
            else:
                others = [(r, i) for r, i in refs if not (r == d["path"] and d["start"] <= i <= d["end"])]
                if not others:
                    ref_txt = "— *(not referenced: unused or entry-point)*"
                else:
                    files = {}
                    for r, i in others:
                        files.setdefault(r, []).append(i)
                    parts = []
                    for r, ls in list(files.items())[:6]:
                        short = r.replace("src/", "").replace("scripts/", "scripts/")
                        l0 = ls[0]
                        parts.append(f"[`{short}:{l0}`]({links.REPO_URL}/blob/{sha}/{r}#L{l0})"
                                     + (f" +{len(ls) - 1}" if len(ls) > 1 else ""))
                    if len(files) > 6:
                        parts.append(f"… +{len(files) - 6} files")
                    ref_txt = "<br>".join(parts)
            indent = "&nbsp;&nbsp;&nbsp;↳ " if "." in d["qual"] else ""
            name = d["qual"].split(".")[-1] if "." in d["qual"] else d["qual"]
            kind = "class " if d["kind"] == "class" else ""
            doc = d["doc"].replace("|", "\\|")[:110]
            out.append(f"| {status} | {indent}{kind}`{name}` | [L{d['start']}–{d['end']} ↗]({url} \"{spec}\") | "
                       f"{doc} | {ref_txt} |")
        out.append("")
    (ROOT / "study_notes" / "10_function_index.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"  wrote study_notes/10_function_index.md ({total} definitions)")


if __name__ == "__main__":
    # make sure the map numbers exist
    import build_map
    build_map.layout()
    main()
