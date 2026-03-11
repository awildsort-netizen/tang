#!.venv/bin/python
"""
demos/heredoc.py
────────────────
A function defined only by its signature and tests — no body.
The container synthesizes an implementation from registered primitives.

Registered building blocks (each adds a distinct semantic type):

    dedupe_items(items: list)         → Deduped         remove duplicates
    sort_deduped(d: Deduped)          → Sorted           alphabetical sort
    filter_sorted(s: Sorted, n: int)  → Filtered         keep top n
    uppercase_filtered(f: Filtered)   → list             uppercase all

The type chain threads them in order:

    list  →  dedupe_items  →  Deduped
                           →  sort_deduped  →  Sorted
                                            →  filter_sorted(n)  →  Filtered
                                                                  →  uppercase_filtered  →  list

Goal signature (no body):

    def process_pipeline(items: list, n: int) -> list:
        "Deduplicate, sort, take the top n items, then uppercase them."

The container proves this is constructible by backward proof search:
starting from `list`, it traces the type chain back to the seeded `items`
and `n`. The synthesized callable IS the proof of constructibility.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass
from inject import injectable, Container

# ── phantom types (typed pipeline stages) ─────────────────────────────────────
# Each type represents one completed processing stage.
# Distinct types make the composition order unambiguous to the resolver.

@dataclass
class Deduped:
    items: list
    def __repr__(self): return f"Deduped({self.items})"

@dataclass
class Sorted:
    items: list
    def __repr__(self): return f"Sorted({self.items})"

@dataclass
class Filtered:
    items: list
    def __repr__(self): return f"Filtered({self.items})"


# ── primitive operations (the axioms / lemmas) ────────────────────────────────

@injectable
def dedupe_items(items: list) -> Deduped:
    "Remove duplicate items, preserving the original order of first occurrences."
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return Deduped(out)

@injectable
def sort_deduped(d: Deduped) -> Sorted:
    "Sort deduplicated items in ascending alphabetical order."
    return Sorted(sorted(d.items))

@injectable
def filter_sorted(s: Sorted, n: int) -> Filtered:
    "Keep the first n items after sorting."
    return Filtered(s.items[:n])

@injectable
def uppercase_filtered(f: Filtered) -> list:
    "Uppercase every string in the filtered list."
    return [x.upper() if isinstance(x, str) else x for x in f.items]


# ── synthesis ─────────────────────────────────────────────────────────────────

def main() -> None:
    print("══ heredoc_synthesis ═══════════════════════════════════════════════\n")

    c = Container(use_global=False)
    c.register(dedupe_items, sort_deduped, filter_sorted, uppercase_filtered)

    # The signature below has NO body — just a name, parameters, return type,
    # and a docstring describing intent.  The container assembles an
    # implementation by treating the parameters as seeds and resolving
    # the return type through the registered primitives.
    #
    # Proof search (backward chaining):
    #   goal: list
    #   ← uppercase_filtered(f: Filtered)
    #   ← filter_sorted(s: Sorted, n: int)       n  ← seeded
    #   ← sort_deduped(d: Deduped)
    #   ← dedupe_items(items: list)               items ← seeded
    process_pipeline = c.synthesize(
        """
        def process_pipeline(items: list, n: int) -> list:
            "Deduplicate, sort, take the top n items, then uppercase."
        """,
        tests=[
            # basic dedup + sort + filter + uppercase
            (
                {"items": ["banana", "apple", "apple", "cherry"], "n": 3},
                ["APPLE", "BANANA", "CHERRY"],
            ),
            # n limits output
            (
                {"items": ["z", "a", "m", "z", "b"], "n": 2},
                ["A", "B"],
            ),
            # single item
            (
                {"items": ["hello", "hello"], "n": 10},
                ["HELLO"],
            ),
            # empty list
            (
                {"items": [], "n": 5},
                [],
            ),
        ],
    )

    print("\n── calling the synthesized function ─────────────────────────────────")
    inputs = ["fig", "apple", "date", "apple", "cherry", "banana", "fig"]
    result = process_pipeline(items=inputs, n=4)
    print(f"  input:  {inputs}")
    print(f"  n=4")
    print(f"  output: {result}")

    assert result == ["APPLE", "BANANA", "CHERRY", "DATE"], (
        f"unexpected result: {result}"
    )

    print("\n── proof structure (all paths to list) ──────────────────────────────")
    c2 = Container(use_global=False, cache=False)
    c2.register(dedupe_items, sort_deduped, filter_sorted, uppercase_filtered)
    c2.seed(items=["b", "a", "a"], n=2)
    paths = c2.enumerate_paths(list)
    for i, p in enumerate(paths, 1):
        chain = " → ".join(getattr(pr, "name", "?") for pr in p.providers)
        print(f"  [{i}] {chain:<60}  cost={p.cost:+.3f}")
        print(f"       result: {p.result}")

    print()
    print("  ✓ synthesized function passes all 4 tests with no body written")
    print("  ✓ implementation assembled from 4 registered primitives only")
    print("  ✓ the signature is the theorem; the registered functions are the axioms")


if __name__ == "__main__":
    main()

