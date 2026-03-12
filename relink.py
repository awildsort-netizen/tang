#!/usr/bin/env python
"""relink.py — fix broken local imports after file renames.

When a module is renamed (e.g. tang.py → codec.py), imports in other files
break.  This script finds those dead imports, embeds each import line together
with all lines that reference its symbols, then ranks every local .py file by
cosine similarity with that query vector.  The best match is proposed as the
corrected module name.

Algorithm
    1. Walk the project for .py files.
    2. For each file, parse `import X` and `from X import Y` statements.
    3. A local import is "dead" when no file X.py (or X/__init__.py) exists in
       the project root — and the name is not a known stdlib/third-party module.
    4. Query vector: n-gram feature hash of (import line + every line in the
       file that mentions at least one imported symbol).
    5. Candidate vector: n-gram feature hash of every def/class line and the
       module docstring in each .py file in the project.
    6. Top candidate by cosine similarity → proposed new module name.

Usage
    python relink.py            # scan cwd, prompt per fix
    python relink.py src/       # scan a different directory
    python relink.py -y         # apply all fixes without prompting
    python relink.py -n 5       # show top 5 candidates per import
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── embedding ─────────────────────────────────────────────────────────────────

_DIM = 256


def _embed(text: str) -> List[float]:
    """Character bigram+trigram feature hash → L2-normalised float vector."""
    vec = [0.0] * _DIM
    t = text.lower()
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            gram = t[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16) % _DIM
            vec[h] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _embed_many(lines: List[str]) -> List[float]:
    """Embed a collection of lines as one combined vector (sum then normalise)."""
    combined = [0.0] * _DIM
    for line in lines:
        ev = _embed(line)
        for j in range(_DIM):
            combined[j] += ev[j]
    norm = sum(v * v for v in combined) ** 0.5
    if norm > 0:
        combined = [v / norm for v in combined]
    return combined


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ── import parsing ─────────────────────────────────────────────────────────────

def _parse_imports(src: str) -> List[Tuple[int, str, List[str], str]]:
    """Return list of (lineno, module, symbols, raw_line) for every import."""
    results = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return results
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                results.append((node.lineno, alias.name, [alias.asname or alias.name], raw))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names = [alias.asname or alias.name for alias in node.names]
                raw = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
                results.append((node.lineno, node.module, names, raw))
    return results


def _usage_lines(src: str, symbols: List[str]) -> List[str]:
    """Lines in src that reference at least one symbol."""
    used = []
    for line in src.splitlines():
        if any(sym in line for sym in symbols):
            used.append(line.strip())
    return used


# ── candidate API surface ──────────────────────────────────────────────────────

def _api_lines(path: Path) -> List[str]:
    """def/class lines + first docstring line from a Python file."""
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    collected: List[str] = []
    try:
        tree = ast.parse(src)
        # module docstring
        if (isinstance(tree, ast.Module) and tree.body and
                isinstance(tree.body[0], ast.Expr) and
                isinstance(tree.body[0].value, ast.Constant)):
            doc = str(tree.body[0].value.value)
            collected.append(doc.splitlines()[0])
    except SyntaxError:
        pass
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") or stripped.startswith("class ") or stripped.startswith("async def "):
            collected.append(stripped)
    return collected


# ── module resolution ─────────────────────────────────────────────────────────

_THIRD_PARTY = {
    "numpy", "scipy", "matplotlib", "sklearn", "scikit_learn", "torch",
    "pandas", "typer", "click", "requests", "pydantic", "umap", "PIL",
    "qdrant_client", "networkx", "sympy", "numba", "tqdm", "rich",
    "yaml", "toml", "dotenv", "fastapi", "flask", "django", "sqlalchemy",
    "pytest", "hypothesis", "attr", "attrs", "cattrs", "msgpack",
}


def _is_stdlib_or_third_party(name: str) -> bool:
    """Return True if name is a stdlib or known third-party module."""
    top = name.split(".")[0]
    if top in _THIRD_PARTY:
        return True
    stdlib = getattr(sys, "stdlib_module_names", None)
    if stdlib is not None:
        return top in stdlib
    # Fallback for Python < 3.10
    _KNOWN_STDLIB = {
        "abc", "ast", "asyncio", "builtins", "collections", "contextlib",
        "copy", "dataclasses", "enum", "functools", "hashlib", "importlib",
        "inspect", "io", "itertools", "json", "logging", "math", "operator",
        "os", "pathlib", "pickle", "platform", "pprint", "queue", "random",
        "re", "shutil", "signal", "socket", "struct", "subprocess", "sys",
        "tempfile", "threading", "time", "traceback", "types", "typing",
        "unittest", "urllib", "uuid", "warnings", "weakref",
    }
    return top in _KNOWN_STDLIB


def _resolve_local(module: str, root: Path) -> Optional[Path]:
    """Return the path of module.py / module/__init__.py under root, or None."""
    parts = module.split(".")
    candidate_file = root.joinpath(*parts).with_suffix(".py")
    candidate_pkg  = root.joinpath(*parts) / "__init__.py"
    if candidate_file.exists():
        return candidate_file
    if candidate_pkg.exists():
        return candidate_pkg
    return None


_SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".tox", "node_modules", "dist", "build"}


def _py_files(root: Path) -> List[Path]:
    """Recursively find .py files, skipping venv / cache / build dirs."""
    result = []
    for path in root.rglob("*.py"):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        result.append(path)
    return sorted(result)


def _find_dead_imports(root: Path) -> List[Dict]:
    """Return list of dead-import records across all .py files under root."""
    py_files = _py_files(root)
    dead = []
    for fpath in py_files:
        try:
            src = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, module, symbols, raw in _parse_imports(src):
            # Only care about simple (non-relative, non-dotted) local names
            if module.startswith("."):
                continue
            top = module.split(".")[0]
            existing = _resolve_local(top, root)
            if existing is not None:
                continue        # resolves fine
            if _is_stdlib_or_third_party(module):
                continue        # stdlib / third-party, not our concern
            usage = _usage_lines(src, symbols)
            dead.append({
                "file":    fpath,
                "lineno":  lineno,
                "module":  module,
                "symbols": symbols,
                "raw":     raw,
                "usage":   usage,
            })
    return dead


def _rank_candidates(query_lines: List[str], candidates: List[Path]) -> List[Tuple[float, Path]]:
    qvec  = _embed_many(query_lines)
    ranked = []
    for cpath in candidates:
        api = _api_lines(cpath)
        if not api:
            continue
        cvec  = _embed_many(api)
        score = _cosine(qvec, cvec)
        ranked.append((score, cpath))
    ranked.sort(reverse=True)
    return ranked


def _apply_fix(fpath: Path, lineno: int, old_module: str, new_module: str) -> None:
    src   = fpath.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines(keepends=True)
    idx   = lineno - 1
    if idx < len(lines):
        # Replace only the module name, not the symbol list
        lines[idx] = re.sub(
            r'\b' + re.escape(old_module) + r'\b',
            new_module,
            lines[idx],
        )
    fpath.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fix broken local imports after file renames.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("root", nargs="?", default=".", help="Project root (default: cwd)")
    parser.add_argument("-y",   action="store_true", help="Apply all fixes without prompting")
    parser.add_argument("-n",   type=int, default=3,  help="Show top N candidates (default: 3)")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    print(f"Scanning {root} …\n")

    dead = _find_dead_imports(root)
    if not dead:
        print("No broken local imports found.")
        return

    all_py = [p for p in _py_files(root) if p.name not in ("relink.py",)]

    fixes: List[Tuple[Dict, str]] = []
    for rec in dead:
        query_lines = [rec["raw"]] + rec["usage"]
        ranked = _rank_candidates(query_lines, [p for p in all_py if p != rec["file"]])

        rel = rec["file"].relative_to(root)
        print(f"  {rel}:{rec['lineno']}  {rec['raw'].strip()}")
        for i, (score, cpath) in enumerate(ranked[:args.n]):
            marker = " ← best match" if i == 0 else ""
            print(f"    [{score:.3f}] {cpath.relative_to(root)}{marker}")

        if ranked:
            fixes.append((rec, ranked[0][1].stem))
        print()

    for rec, new_module in fixes:
        if args.y:
            _apply_fix(rec["file"], rec["lineno"], rec["module"], new_module)
            print(f"  ✓ {rec['file'].relative_to(root)}:{rec['lineno']}  {rec['module']} → {new_module}")
        else:
            ans = input(f"  Fix '{rec['module']}' → '{new_module}' in {rec['file'].relative_to(root)}? [y/N] ")
            if ans.strip().lower() == "y":
                _apply_fix(rec["file"], rec["lineno"], rec["module"], new_module)
                print(f"  ✓ fixed")


if __name__ == "__main__":
    main()
