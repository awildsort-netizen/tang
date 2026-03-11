#!/usr/bin/env python
"""
stack_field.py — Semantic Attention Over Execution State

Stack frames, variables, and callables treated as tokens in an execution field.
Qdrant provides semantic attention over this field so the runtime can surface
the most relevant parts of its own active geometry.

  capture_frames()    — walk Python inspect stack → list[FrameItem]
  embed(text)         — character n-gram hashing → float32 vector
  StackField          — Qdrant-backed semantic index + relevance scorer
  StackField.render() — terminal view ranked by R_i score

Relevance score:
  R_i = semantic_sim(e_i, q) · depth_weight(d_i) · recency_weight(t_i)

Source position tiers (best Python wins automatically):
  ≥3.14  FrameInfo.positions + dis(show_positions=True) — exact expression spans
  ≥3.11  FrameInfo.positions + co_positions()           — column-precise extraction
  <3.11  line-based only                                — source line only

Swap embed() for any sentence-transformer or OpenAI embedding in one line.
"""

from __future__ import annotations

import hashlib
import inspect
import linecache
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# ── Python version tier ───────────────────────────────────────────────────────

_PY = sys.version_info

def _position_tier() -> str:
    if _PY >= (3, 14): return "3.14"
    if _PY >= (3, 11): return "3.11"
    return "legacy"

_TIER = _position_tier()


# ── source-position helpers ───────────────────────────────────────────────────

def _extract_lambda_span(fn: Any) -> str | None:
    """
    Return the precise lambda expression text, e.g. 'lambda x: foo(x, mode="shadow")'.

    ≥3.11: uses co_positions() to locate body start/end columns, then
           searches backwards for the 'lambda' keyword on that source line.
    <3.11: falls back to inspect.getsource() → regex for the lambda expression.
    """
    code = getattr(fn, "__code__", None)
    if code is None:
        return None

    filename = getattr(code, "co_filename", "")
    if not filename or filename.startswith("<"):
        return None

    lineno = code.co_firstlineno
    source_line = linecache.getline(filename, lineno)
    if not source_line:
        return None

    if _PY >= (3, 11):
        try:
            # Collect positions for all bytecode instructions.
            # Skip the RESUME preamble (col_offset == 0, end_col_offset == 0).
            positions = [
                p for p in code.co_positions()
                if p[2] is not None and p[3] is not None
                and not (p[2] == 0 and p[3] == 0)
            ]
            if positions:
                body_start = min(p[2] for p in positions)
                # Max end col restricted to same line as lineno
                same_line = [p for p in positions if p[0] == lineno]
                if same_line:
                    body_end = max(p[3] for p in same_line)
                    lambda_start = source_line.rfind("lambda", 0, body_start + 1)
                    if lambda_start >= 0:
                        return source_line[lambda_start:body_end].strip()
        except Exception:
            pass

    # ≤3.10 fallback: getsource → find the lambda expression via regex
    try:
        src = inspect.getsource(fn).strip()
        src = re.sub(r"\s+", " ", src)
        m = re.search(r"lambda\b[^:]*:.*", src)
        if m:
            return m.group(0)[:64]
        return src[:64]
    except (OSError, TypeError):
        return None


def _get_frame_expression(
    frame_info: inspect.FrameInfo,
) -> tuple[str, str] | None:
    """
    Return (expression_text, tier_label) for the expression currently
    executing in a live frame.

    ≥3.11: extracts the precise sub-expression using FrameInfo.positions.
    <3.11: returns the current source line, stripped.
    """
    if _PY >= (3, 11):
        try:
            pos = frame_info.positions       # dis.Positions object
            if (pos is not None and
                    pos.col_offset is not None and
                    pos.end_col_offset is not None):
                line = linecache.getline(
                    frame_info.filename, pos.lineno
                )
                if line:
                    expr = line[pos.col_offset:pos.end_col_offset].strip()
                    if expr:
                        return expr, _TIER
        except AttributeError:
            pass

    # fallback: code_context line
    ctx = frame_info.code_context
    if ctx:
        return ctx[0].strip(), "legacy"
    return None

# ── embedding ─────────────────────────────────────────────────────────────────

_EMBED_DIM = 256


def embed(text: str, dim: int = _EMBED_DIM) -> np.ndarray:
    """
    Character n-gram feature hashing → L2-normalized float32 vector.
    No model download required.  Captures lexical/substring similarity.
    Swap this function for sentence-transformers or an API embedding at will.
    """
    text = text.lower()
    vec = np.zeros(dim, dtype=np.float32)
    # bigrams + trigrams
    for n in (2, 3):
        for i in range(len(text) - n + 1):
            gram = text[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16) % dim
            vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


# ── FrameItem ─────────────────────────────────────────────────────────────────

@dataclass
class FrameItem:
    item_id: int
    depth: int
    fn_name: str
    kind: str           # "frame" | "local" | "callable" | "overflow"
    name: str           # variable name, or fn_name for frame-level items
    text: str           # semantic summary (what gets embedded + displayed)
    raw: Any = None     # original value
    call_index: int = 0 # monotonic order for recency weighting
    source_span: str = ""    # precise expression text when available
    position_tier: str = ""  # "3.14" | "3.11" | "legacy" | ""


# ── semantic summarizers ──────────────────────────────────────────────────────

def _truncate(s: str, n: int = 48) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def summarize_local(name: str, value: Any) -> str:
    """Produce a compact semantic string for a local variable."""
    raw = repr(value)
    if callable(value):
        return summarize_callable(value)
    if isinstance(value, str):
        return f"{name}='{_truncate(value)}'"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(repr(x) for x in value[:4])
        suffix = ", …" if len(value) > 4 else ""
        bracket = "[]" if isinstance(value, list) else "()"
        return f"{name}={bracket[0]}{inner}{suffix}{bracket[1]}"
    if isinstance(value, dict):
        inner = ", ".join(f"{k}:{repr(v)}" for k, v in list(value.items())[:3])
        suffix = ", …" if len(value) > 3 else ""
        return f"{name}={{{inner}{suffix}}}"
    return f"{name}={_truncate(raw)}"


def summarize_callable(fn: Any) -> str:
    """
    Produce a compact summary of a callable / lambda.
    ≥3.11: extracts the exact lambda expression via co_positions().
    <3.11: falls back to inspect.getsource() full-line approach.
    """
    name = getattr(fn, "__name__", None)
    if name and name != "<lambda>":
        try:
            sig = str(inspect.signature(fn))
        except (ValueError, TypeError):
            sig = "(...)"
        return f"fn {name}{sig}"
    # lambda: try precise extraction first
    precise = _extract_lambda_span(fn)
    if precise:
        return f"λ {_truncate(precise, 60)}"
    return "λ <anonymous>"


def summarize_frame(fn_name: str, locals_dict: dict[str, Any]) -> str:
    """One-line frame summary: fn_name(key=val, …)"""
    parts = []
    for k, v in list(locals_dict.items())[:4]:
        if k.startswith("_"):
            continue
        try:
            parts.append(f"{k}={_truncate(repr(v), 20)}")
        except Exception:
            pass
    args = ", ".join(parts)
    return f"{fn_name}({args})"


# ── live frame capture ────────────────────────────────────────────────────────

def capture_frames(skip: int = 1) -> list[FrameItem]:
    """
    Walk the live Python call stack and produce FrameItems.
    skip: how many innermost frames to omit (usually 1 to hide capture_frames itself).

    ≥3.11: each frame item includes source_span (the exact expression currently
           executing) and position_tier derived from FrameInfo.positions.
    <3.11: source_span is the current source line, stripped.
    """
    items: list[FrameItem] = []
    counter = 0
    raw_stack = inspect.stack()[skip:]

    for depth, frame_info in enumerate(raw_stack):
        fn_name = frame_info.function
        loc = dict(frame_info.frame.f_locals)

        # Expression-level precision from position tier
        expr_result = _get_frame_expression(frame_info)
        source_span, tier = expr_result if expr_result else ("", "legacy")

        # frame-level item: text uses source_span if it adds info beyond fn name
        frame_text = summarize_frame(fn_name, loc)
        if source_span and source_span != fn_name and len(source_span) > 2:
            annotated = f"{frame_text}  ⌖{source_span}"
        else:
            annotated = frame_text

        items.append(FrameItem(
            item_id=counter,
            depth=depth,
            fn_name=fn_name,
            kind="frame",
            name=fn_name,
            text=annotated,
            raw=None,
            call_index=counter,
            source_span=source_span,
            position_tier=tier,
        ))
        counter += 1

        # per-local items
        for k, v in loc.items():
            if k.startswith("_"):
                continue
            is_callable = callable(v)
            kind = "callable" if is_callable else "local"
            text = summarize_callable(v) if is_callable else summarize_local(k, v)

            # For lambdas, try to get the precise span as source_span
            span = ""
            if is_callable and getattr(getattr(v, "__code__", None), "__name__", None) in (None, "<lambda>"):
                span = _extract_lambda_span(v) or ""

            items.append(FrameItem(
                item_id=counter,
                depth=depth,
                fn_name=fn_name,
                kind=kind,
                name=k,
                text=text,
                raw=v,
                call_index=counter,
                source_span=span,
                position_tier=_TIER if span else "",
            ))
            counter += 1

    return items


# ── StackField ────────────────────────────────────────────────────────────────

class StackField:
    """
    Qdrant-backed semantic index over a set of FrameItems.

    The stack is the foreground field.
    Qdrant is the shadow memory field.
    Relevance is the attention bridge between them.

    R_i = semantic_sim(e_i, q) · depth_weight(d_i) · recency_weight(t_i)
    """

    COLLECTION = "stack_field"

    def __init__(
        self,
        dim: int = _EMBED_DIM,
        depth_decay: float = 0.15,   # how much to boost shallower frames
        recency_decay: float = 0.05, # how much to boost earlier items
        alpha: float = 1.0,          # semantic weight
        beta: float = 0.3,           # depth weight
        gamma: float = 0.1,          # recency weight
    ) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.dim = dim
        self.depth_decay = depth_decay
        self.recency_decay = recency_decay
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        self._items: list[FrameItem] = []
        self._max_depth: int = 1
        self._total: int = 1

    def index(self, items: list[FrameItem]) -> None:
        from qdrant_client.models import PointStruct

        self._items = items
        self._max_depth = max((it.depth for it in items), default=1) + 1
        self._total = max(len(items), 1)

        points = []
        for it in items:
            vec = embed(it.text, self.dim).tolist()
            points.append(PointStruct(
                id=it.item_id,
                vector=vec,
                payload={
                    "depth": it.depth,
                    "fn_name": it.fn_name,
                    "kind": it.kind,
                    "name": it.name,
                    "text": it.text,
                    "call_index": it.call_index,
                },
            ))

        self._client.upsert(collection_name=self.COLLECTION, points=points)

    def query(self, text: str, top_k: int = 12) -> list[tuple[FrameItem, float]]:
        """Return (item, R_i score) sorted descending."""
        q_vec = embed(text, self.dim).tolist()
        results = self._client.query_points(
            collection_name=self.COLLECTION,
            query=q_vec,
            limit=min(top_k * 3, len(self._items)),
            with_payload=True,
        ).points

        id_to_item = {it.item_id: it for it in self._items}
        scored: list[tuple[FrameItem, float]] = []

        for hit in results:
            item = id_to_item.get(hit.id)
            if item is None:
                continue
            sem = float(hit.score)                            # cosine similarity ∈ [-1,1]
            sem_norm = (sem + 1.0) / 2.0                     # → [0,1]
            depth_w = 1.0 + self.beta * math.exp(            # shallower = closer to surface
                -self.depth_decay * item.depth
            )
            recency_w = 1.0 + self.gamma * math.exp(         # earlier in trace = more weight
                -self.recency_decay * item.call_index
            )
            r_i = self.alpha * sem_norm * depth_w * recency_w
            scored.append((item, round(r_i, 4)))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    # ── terminal renderer ─────────────────────────────────────────────────────

    def render(
        self,
        query: str,
        top_k: int = 10,
        bar_width: int = 10,
        max_score: float = 1.6,
    ) -> None:
        """
        Print a ranked semantic view of the stack against `query`.
        Groups results by frame, shows per-item relevance bars.

        Frame headers include a position-tier badge when source_span is available:
          ⌖3.14  expression-precise (col_offset from FrameInfo.positions)
          ⌖3.11  column-precise     (co_positions())
          (none) line-based
        """
        results = self.query(query, top_k=top_k)

        # ANSI helpers
        def cyan(s: str) -> str:    return f"\033[96m{s}\033[0m"
        def yellow(s: str) -> str:  return f"\033[93m{s}\033[0m"
        def dim(s: str) -> str:     return f"\033[2m{s}\033[0m"
        def bold(s: str) -> str:    return f"\033[1m{s}\033[0m"
        def red(s: str) -> str:     return f"\033[91m{s}\033[0m"
        def green(s: str) -> str:   return f"\033[92m{s}\033[0m"

        def bar(score: float, width: int = bar_width, max_s: float = max_score) -> str:
            frac = min(score / max_s, 1.0)
            filled = round(frac * width)
            empty = width - filled
            return "▓" * filled + "░" * empty

        def tier_badge(item: FrameItem) -> str:
            t = item.position_tier
            if t in ("3.14", "3.11"):
                return green(f" ⌖{t}")
            return ""

        # group items by depth/fn_name
        frame_scores: dict[int, float] = {}
        for item, score in results:
            key = item.depth
            if key not in frame_scores or score > frame_scores[key]:
                frame_scores[key] = score

        # header
        width = 72
        print()
        print(bold("STACK FIELD") + dim(f"  [Python {_PY.major}.{_PY.minor} · {_TIER} positions]"))
        print(dim("─" * width))
        print(f"  query: {yellow(repr(query))}")
        print(dim("─" * width))

        frame_items = [(it, sc) for it, sc in results if it.kind == "frame"]
        local_items  = [(it, sc) for it, sc in results if it.kind != "frame"]

        depths_seen: list[int] = []
        for it, _ in frame_items:
            if it.depth not in depths_seen:
                depths_seen.append(it.depth)
        for it, _ in local_items:
            if it.depth not in depths_seen:
                depths_seen.append(it.depth)
        depths_seen.sort()

        depth_to_frame: dict[int, tuple[FrameItem, float]] = {}
        for it, sc in results:
            if it.kind == "frame":
                depth_to_frame[it.depth] = (it, sc)

        depth_to_locals: dict[int, list[tuple[FrameItem, float]]] = {}
        for it, sc in local_items:
            depth_to_locals.setdefault(it.depth, []).append((it, sc))

        for d in depths_seen:
            if d in depth_to_frame:
                fit, fsc = depth_to_frame[d]
                prefix = f"#{d:02d}"
                b = bar(fsc)
                score_str = f"{fsc:.3f}"
                badge = tier_badge(fit)
                frame_text = _truncate(fit.text, 44)
                print(f"  {cyan(prefix)} {frame_text:<44}  {b}  {bold(score_str)}{badge}")
                if fit.source_span and fit.source_span not in fit.text:
                    span_text = _truncate(fit.source_span, 60)
                    print(f"     {dim('⌖')} {dim(span_text)}")
            else:
                print(f"  {dim(f'#{d:02d}')} {dim('(frame not ranked)')}")

            for lit, lsc in sorted(
                depth_to_locals.get(d, []), key=lambda x: -x[1]
            ):
                # avoid "λ λ ..." when text already starts with the lambda symbol
                is_lambda_text = lit.text.startswith("λ")
                kind_tag = "λ" if lit.kind == "callable" and not is_lambda_text else " "
                b = bar(lsc)
                score_str = f"{lsc:.3f}"
                badge = tier_badge(lit)
                if lit.kind == "overflow":
                    text_col = red(_truncate(lit.text, 46))
                else:
                    text_col = _truncate(lit.text, 46)
                print(f"    {kind_tag} {text_col:<46}  {b}  {score_str}{badge}")

        if not depths_seen:
            print(dim("  (no results)"))

        print(dim("─" * width))
        print(f"  {len(results)} items shown  |  {len(self._items)} indexed")
        print()


# ── demo ───────────────────────────────────────────────────────────────────────

def demo() -> None:
    # Manually constructed stack matching the architecture diagram.
    # Represents a running Tellah-style agent mid-execution.
    items = [
        # ── frame 0: top-level agent ──────────────────────────────────────────
        FrameItem(0,  0, "agent",    "frame",    "agent",
                  "agent(task='explain eclipse coincidence', tick=14)", call_index=0),
        FrameItem(1,  0, "agent",    "local",    "task",
                  "task='explain eclipse coincidence'", call_index=1),
        FrameItem(2,  0, "agent",    "local",    "tick",
                  "tick=14", call_index=2),
        FrameItem(3,  0, "agent",    "local",    "intent",
                  "intent='clarify'", call_index=3),
        FrameItem(4,  0, "agent",    "local",    "uncertainty",
                  "uncertainty=0.72", call_index=4),

        # ── frame 1: search ───────────────────────────────────────────────────
        FrameItem(5,  1, "search",   "frame",    "search",
                  "search(query='saros cycle moon shadow')", call_index=5),
        FrameItem(6,  1, "search",   "local",    "query",
                  "query='saros cycle moon shadow'", call_index=6),
        FrameItem(7,  1, "search",   "local",    "hits",
                  "hits=12", call_index=7),
        FrameItem(8,  1, "search",   "local",    "top_result",
                  "top_result='The saros is a period of 6585 days…'", call_index=8),

        # ── frame 2: reflect ──────────────────────────────────────────────────
        FrameItem(9,  2, "reflect",  "frame",    "reflect",
                  "reflect(topic='eclipse geometry', mode='poetic')", call_index=9),
        FrameItem(10, 2, "reflect",  "local",    "topic",
                  "topic='eclipse geometry'", call_index=10),
        FrameItem(11, 2, "reflect",  "local",    "mode",
                  "mode='poetic'", call_index=11),
        FrameItem(12, 2, "reflect",  "local",    "mem",
                  "mem=['saros', 'moon', 'coincidence', 'shadow']", call_index=12),
        FrameItem(13, 2, "reflect",  "local",    "energy",
                  "energy=0.61", call_index=13),

        # ── frame 3: recurse (deep) ───────────────────────────────────────────
        FrameItem(14, 3, "recurse",  "frame",    "recurse",
                  "recurse(depth=3, mode='shadow', topic='eclipse geometry')", call_index=14),
        FrameItem(15, 3, "recurse",  "local",    "note",
                  "note='windows…projections…cascading light patterns'", call_index=15),
        FrameItem(16, 3, "recurse",  "callable", "cb",
                  "λ y: compress(y, mode='shadow', collapse=True)", call_index=16),
        FrameItem(17, 3, "recurse",  "local",    "I",
                  "I=0.12", call_index=17),
        FrameItem(18, 3, "recurse",  "local",    "basin",
                  "basin='glimmer'", call_index=18),
        FrameItem(19, 3, "recurse",  "local",    "retry_count",
                  "retry_count=1", call_index=19),
        FrameItem(20, 3, "recurse",  "local",    "logger",
                  "logger=<StreamLogger>", call_index=20),

        # ── frame 4: conjugate (overflow territory) ───────────────────────────
        FrameItem(21, 4, "conjugate","frame",    "conjugate",
                  "conjugate(depth=4, summary='recursion compressed')", call_index=21),
        FrameItem(22, 4, "conjugate","overflow", "overflow_note",
                  "overflowed: depth exceeded threshold, spilled to conjugate", call_index=22),
        FrameItem(23, 4, "conjugate","local",    "compressed",
                  "compressed='eclipse…saros…poetic…12 frames→summary'", call_index=23),
    ]

    sf = StackField()
    sf.index(items)

    queries = [
        "moon eclipse geometry alignment",
        "recursion overflow conjugate threshold",
        "basin attractor glimmer poetic",
    ]

    for q in queries:
        sf.render(q, top_k=10)


def demo_live_capture() -> None:
    """
    Demonstrate capture_frames() on a real Python call stack with lambdas,
    showing position-tier badges in the rendered output.
    """
    import operator

    def inner(query: str, transform, scale: float) -> None:
        result = transform(scale)
        items = capture_frames(skip=1)
        sf = StackField()
        sf.index(items)
        print(f"\n── live capture from inside inner() ──")
        sf.render(query, top_k=8)

    def outer(topic: str, mode: str = "poetic") -> None:
        cb = lambda x: x * 3.14159 + 1          # will be extracted precisely
        reduce_fn = lambda x: x ** 0.5 if x > 0 else 0.0   # another lambda
        inner("lambda transform scale function", cb, scale=2.0)

    outer(topic="eclipse geometry", mode="shadow")


if __name__ == "__main__":
    demo()
    demo_live_capture()
