#!/usr/bin/env python3
"""
Turn *symbol names* into GitHub links that point at the exact lines.

Every code link in study_notes/*.md is written like this:

    [`forward` ↗](<url> "src/model/language_model.py::TransformerLanguageModel.forward")

The part in quotes (the markdown link *title*, shown as a tooltip on GitHub) is
the "spec". This script reads the spec, finds the lines with Python's `ast`
module, and rewrites <url> to

    https://github.com/MaharshiOzaOG/lab3-mmoza/blob/<sha>/<path>#L<start>-L<end>

So when the code changes, just re-run:

    python study_notes/tools/links.py            # rewrite links in place
    python study_notes/tools/links.py --check    # only report broken specs

Spec forms
    path                         -> whole file
    path::Name                   -> a top-level function / class
    path::Class.method           -> a method
    path::Symbol@text            -> first line inside Symbol containing `text`
    path::Symbol@text..text2     -> from the line with `text` to the line with `text2`
    path@text                    -> first line in the file containing `text`
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/MaharshiOzaOG/lab3-mmoza"
CODE_DIRS = ["src", "scripts", "configs", "submission", "tests", "pyproject.toml"]

LINK_RE = re.compile(r'\]\((?P<url>[^\s)]*)\s+"(?P<spec>[^"]+)"\)')


def code_sha() -> str:
    """SHA of the last commit that touched code (docs-only commits do not move links)."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", *CODE_DIRS],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if not out:
        raise SystemExit("could not determine code SHA (shallow clone? run `git fetch --unshallow`)")
    return out


@lru_cache(maxsize=None)
def file_lines(path: str) -> list[str]:
    p = ROOT / path
    if not p.exists():
        raise KeyError(f"file not found: {path}")
    return p.read_text(encoding="utf-8").splitlines()


@lru_cache(maxsize=None)
def symbols(path: str) -> dict[str, tuple[int, int]]:
    """Map 'Name' and 'Class.method' -> (start_line, end_line), 1-based, inclusive."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    table: dict[str, tuple[int, int]] = {}

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                table.setdefault(name, (start, child.end_lineno))
                if isinstance(child, ast.ClassDef):
                    visit(child, name + ".")
    visit(tree)
    return table


def resolve(spec: str) -> tuple[str, int | None, int | None]:
    """Return (path, start, end). start/end are None for a whole-file link."""
    text_part = None
    if "@" in spec:
        spec, text_part = spec.split("@", 1)
    if "::" in spec:
        path, sym = spec.split("::", 1)
    else:
        path, sym = spec, None
    lines = file_lines(path)

    if sym is not None:
        if not path.endswith(".py"):
            raise KeyError(f"symbols only work in .py files: {spec}")
        table = symbols(path)
        if sym not in table:
            raise KeyError(f"symbol '{sym}' not found in {path}")
        lo, hi = table[sym]
    else:
        lo, hi = 1, len(lines)

    if text_part is None:
        return (path, lo, hi) if sym else (path, None, None)

    first, _, second = text_part.partition("..")

    def find(needle, start):
        for i in range(start, hi + 1):
            if needle in lines[i - 1]:
                return i
        raise KeyError(f"text '{needle}' not found in {path}{'::' + sym if sym else ''} (lines {start}-{hi})")

    a = find(first, lo)
    b = find(second, a) if second else a
    return path, a, b


def to_url(sha: str, spec: str) -> str:
    path, a, b = resolve(spec)
    url = f"{REPO_URL}/blob/{sha}/{path}"
    if a is not None:
        url += f"#L{a}" if a == b else f"#L{a}-L{b}"
    return url


def process(md_path: Path, sha: str, check: bool) -> tuple[int, list[str]]:
    text = md_path.read_text(encoding="utf-8")
    errors: list[str] = []
    count = 0

    def repl(m):
        nonlocal count
        spec = m.group("spec")
        if "::" not in spec and "@" not in spec and not (ROOT / spec).exists():
            return m.group(0)  # an ordinary link title, not a spec
        try:
            url = to_url(sha, spec)
        except KeyError as exc:
            errors.append(f"{md_path.name}: {exc}")
            return m.group(0)
        count += 1
        return f'] ({url} "{spec}")'.replace("] (", "](", 1)

    new = LINK_RE.sub(repl, text)
    if not check and new != text:
        md_path.write_text(new, encoding="utf-8")
    return count, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="do not write, only validate")
    ap.add_argument("--sha", default=None, help="override the commit SHA used in links")
    args = ap.parse_args()
    sha = args.sha or code_sha()
    total, all_errors = 0, []
    for md in sorted((ROOT / "study_notes").rglob("*.md")):
        n, errs = process(md, sha, args.check)
        total += n
        all_errors += errs
    print(f"sha={sha[:10]}  links resolved={total}  errors={len(all_errors)}")
    for e in all_errors:
        print("  ERROR", e)
    sys.exit(1 if all_errors else 0)


if __name__ == "__main__":
    main()
