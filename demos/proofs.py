#!.venv/bin/python
"""
demos/proofs.py
───────────────
The same goal type — Report — has three distinct proof paths:

    path 1 (fast):    RawData  →  fast_summary  →  Report
    path 2 (cached):  RawData  →  cached_summary →  Report
    path 3 (rich):    RawData  →  Schema  →  rich_summary  →  Report

enumerate_paths() returns all three, ranked by MDL-style cost.
The demo shows how the ranking shifts when the semantic context changes —
exactly as a theorem prover switches between proof strategies based on hints.

This is the Curry–Howard bridge made concrete:
  - each provider is an inference rule
  - each path is a complete proof derivation
  - cost = depth − 0.5 × semantic_score (lower = preferred proof)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass
from inject import injectable, Container, ProofPath

# ── domain types ─────────────────────────────────────────────────────────────

@dataclass
class RawData:
    rows: list
    def __repr__(self): return f"RawData({len(self.rows)} rows)"

@dataclass
class Schema:
    fields: list
    def __repr__(self): return f"Schema({self.fields})"

@dataclass
class Report:
    kind: str
    content: str
    def __repr__(self): return f"Report({self.kind!r}: {self.content[:40]!r})"


# ── providers ─────────────────────────────────────────────────────────────────

@injectable
def fast_summary(data: RawData) -> Report:
    "Fast lightweight summary. No validation — raw row count and first item."
    content = f"{len(data.rows)} rows, first={data.rows[0] if data.rows else None}"
    return Report(kind="fast", content=content)

@injectable
def cached_summary(data: RawData) -> Report:
    "Cached aggregation summary. Pre-computed statistics for repeat queries."
    avg = sum(data.rows) / len(data.rows) if data.rows else 0
    content = f"avg={avg:.2f}, n={len(data.rows)}"
    return Report(kind="cached", content=content)

@injectable
def infer_schema(data: RawData) -> Schema:
    "Infer schema by inspecting row types."
    fields = list({type(r).__name__ for r in data.rows})
    return Schema(fields=fields)

@injectable
def rich_summary(data: RawData, schema: Schema) -> Report:
    "Rich validated report. Full schema inspection, type-checked fields."
    content = f"schema={schema.fields}, rows={len(data.rows)}"
    return Report(kind="rich", content=content)


# ── helper to print a proof table ─────────────────────────────────────────────

def print_paths(paths: list[ProofPath], header: str) -> None:
    print(f"\n── {header} {'─' * max(0, 60 - len(header))}")
    for i, p in enumerate(paths, 1):
        chain = " → ".join(getattr(pr, "name", "?") for pr in p.providers)
        print(
            f"  [{i}] {chain:<45}"
            f"  cost={p.cost:+.3f}"
            f"  depth={p.depth}"
            f"  score={p.semantic_score:.3f}"
        )
        print(f"       result: {p.result}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("══ multiple_proofs ═════════════════════════════════════════════════\n")

    sample = RawData(rows=[3, 1, 4, 1, 5, 9])

    # ── no context: neutral ranking ───────────────────────────────────────────
    c = Container(use_global=False, cache=False)
    c.register(fast_summary, cached_summary, infer_schema, rich_summary)
    c.seed_value(RawData, sample)

    paths = c.enumerate_paths(Report)
    print_paths(paths, "Neutral context — all three proofs ranked by cost")
    assert len(paths) == 3, f"expected 3 proofs, got {len(paths)}"
    kinds = {p.result.kind for p in paths}
    assert kinds == {"fast", "cached", "rich"}

    # ── context: prefer fast ──────────────────────────────────────────────────
    c.context("fast raw lightweight no validation")
    paths_fast = c.enumerate_paths(Report)
    print_paths(paths_fast, "Context: 'fast raw lightweight'")
    best_fast = paths_fast[0].result.kind
    print(f"  → best proof: {best_fast!r}")

    # ── context: prefer rich ──────────────────────────────────────────────────
    c.context("rich validated schema type-checked fields")
    paths_rich = c.enumerate_paths(Report)
    print_paths(paths_rich, "Context: 'rich validated schema'")
    best_rich = paths_rich[0].result.kind
    print(f"  → best proof: {best_rich!r}")

    # ── context: prefer cached ────────────────────────────────────────────────
    c.context("cached aggregate statistics repeat query performance")
    paths_cached = c.enumerate_paths(Report)
    print_paths(paths_cached, "Context: 'cached aggregate statistics'")
    best_cached = paths_cached[0].result.kind
    print(f"  → best proof: {best_cached!r}")

    print()
    assert best_fast   == "fast",   f"fast context should prefer fast, got {best_fast!r}"
    assert best_rich   == "rich",   f"rich context should prefer rich, got {best_rich!r}"
    assert best_cached == "cached", f"cached context should prefer cached, got {best_cached!r}"
    print("  ✓ context correctly steers proof selection in all three cases")
    print("  ✓ same goal type, three distinct proofs, ranked dynamically")


if __name__ == "__main__":
    main()
