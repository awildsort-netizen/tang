#!/usr/bin/env python
"""
inject.py — Implicit Dependency Weaver

Composes Python functions automatically from type hints and parameter names.
Selects between competing implementations using semantic embedding — the same
n-gram hash approach as stack_field.py, optionally backed by Qdrant.

────────────────────────────────────────────────────────────────────────────
Quick start

    from inject import injectable, Container

    @injectable
    def make_config(env: str) -> Config:
        return Config(env)

    @injectable
    def make_client(config: Config) -> Client:
        return Client(config.endpoint)

    c = Container().seed(env="prod")
    client = c.get(Client)            # auto-composed

────────────────────────────────────────────────────────────────────────────
Multiple implementations — semantic selection

When several providers return the same type, the container embeds the
construction context (param name + type name + optional query) and picks
the semantically nearest provider.  When no explicit context is set,
the container derives it automatically from the live call stack or the
active PhaseTrace — so the right provider is chosen based on *where in
the program* the resolution is happening:

    @injectable
    def make_fast_parser(raw: bytes) -> Parser:
        "Tokenizes quickly, skips validation."

    @injectable
    def make_strict_parser(raw: bytes, schema: Schema) -> Parser:
        "Validates every token against the schema."

    # Inside a function called "validate_schema_input", the strict
    # parser will be selected automatically — no c.context() needed.

────────────────────────────────────────────────────────────────────────────
Library extension points — locality-based callbacks

Libraries declare customization seams with @extension_point and ship a
default implementation.  Users drop in @injectable providers returning the
same type.  The container picks the user's implementation over the default,
choosing among multiple user providers by runtime call-site locality:

    # library side
    @extension_point(description="Format pipeline output")
    def default_formatter(data: RawData) -> Formatter:
        return PlainFormatter(data)

    # user side — no registration call needed
    @injectable
    def csv_formatter(data: RawData) -> Formatter:
        "CSV output for spreadsheet export."
        return CsvFormatter(data)

    pipeline.run(data)   # automatically picks csv_formatter when called
                         # from a context whose stack mentions "csv export"

────────────────────────────────────────────────────────────────────────────
Recursive construction — cycles as fixed points

A circular dependency is treated as a recursive construction request.
The container looks for a *base case*: a provider that returns the type
without requiring the type itself as a dependency.

    @injectable(base=True)
    def leaf_node() -> Node:          # base case — no Node dep
        return Node(None, None)

    @injectable
    def make_node(value: int, child: Node) -> Node:   # recursive
        return Node(value, child)

    c.seed(value=7)
    node = c.get(Node)                # → make_node(7, leaf_node())

    # The cycle Node → Node is resolved by grounding at leaf_node.

────────────────────────────────────────────────────────────────────────────
List collection

    writers = c.get(list[Writer])     # every Writer provider, composed

────────────────────────────────────────────────────────────────────────────
Qdrant-backed selection

    from qdrant_client import QdrantClient
    qc = QdrantClient(":memory:")
    c.use_qdrant(qc)                  # indexes all providers as vectors
    c.context("fast streaming output")
    writer = c.get(Writer)            # nearest provider by cosine similarity

────────────────────────────────────────────────────────────────────────────
Behavior-driven heredocs

    c.add_behavior(
        \"""
        def process(items: list[str], limit: int = 10) -> list[str]:
            return [s.upper() for s in items[:limit]]
        \""",
        tests=[({"items": ["a","b"]}, ["A","B"])],
    )

────────────────────────────────────────────────────────────────────────────
Unified decorator

    from inject import tang

    @tang                                # injectable + traced
    def make_client(config: Config) -> Client: ...

    @tang(extension=True, description="Format output")   # library seam
    def default_formatter(data: RawData) -> Formatter:
        "Plain text fallback."
        return PlainFormatter(data)

    @tang                                # user override — auto-preferred
    def my_formatter(data: RawData) -> Formatter:
        "Rich HTML formatter for web contexts."
        return HtmlFormatter(data)

────────────────────────────────────────────────────────────────────────────
Tracing integration

    pt = PhaseTrace()
    with pt.session():
        result = c.get(Pipeline)      # every provider call is traced

    pt.plot_phase_sync("sync.png")    # did sub-components phase-lock?
    pt.annotate_conjugate()           # free energy per provider
"""

import ast
import hashlib
import inspect
import textwrap
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, get_type_hints

import numpy as np


# ── proof path ────────────────────────────────────────────────────────────────

@dataclass
class ProofPath:
    """
    A complete proof derivation — one valid way to construct a type.

    Analogous to a proof tree in type theory:
      - providers   = the sequence of rules (constructors) applied
      - result      = the term constructed (the proof object)
      - depth       = proof complexity (number of construction steps)
      - semantic_score = how well each step matched the context (higher = better)
      - cost        = depth - 0.5 * semantic_score  (lower = preferred)
    """
    providers: list          # Provider objects in resolution order, root first
    result: Any              # the constructed value
    depth: int               # total construction steps
    semantic_score: float    # cumulative cosine similarity across selections

    @property
    def cost(self) -> float:
        """MDL-style cost: prefer short paths that match context well."""
        return self.depth - 0.5 * self.semantic_score

    def show(self) -> str:
        chain = " → ".join(
            getattr(p, "name", str(p)) for p in self.providers
        ) or "(seed)"
        return (
            f"{chain}\n"
            f"    result={self.result!r}  "
            f"depth={self.depth}  "
            f"score={self.semantic_score:.3f}  "
            f"cost={self.cost:.3f}"
        )


# ── exceptions ────────────────────────────────────────────────────────────────

class ResolutionError(Exception):
    """Cannot find a provider for the requested type."""

class AmbiguousProviderError(Exception):
    """Multiple providers tied on semantic score and name scoring."""

class BehaviorTestError(Exception):
    """Behavior's test cases failed — function not registered."""

class CircularDependencyError(Exception):
    """Cycle in the provider graph with no base case to ground it."""


# ── embedding (n-gram hash, same as stack_field.py) ──────────────────────────

_EMBED_DIM = 256


def _embed_text(text: str) -> np.ndarray:
    """
    Character bigram+trigram feature hash → 256-dim L2-normalised vector.
    No model, no external deps.  Same approach as stack_field.embed().
    """
    vec = np.zeros(_EMBED_DIM, dtype=np.float32)
    text = (text or "").lower()
    for n in (2, 3):
        for i in range(len(text) - n + 1):
            h = int(hashlib.md5(text[i:i + n].encode()).hexdigest(), 16) % _EMBED_DIM
            vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))   # both already L2-normed


# ── global provider registry ──────────────────────────────────────────────────

_GLOBAL_PROVIDERS: list["Provider"] = []


def injectable(_fn: Optional[Callable] = None, *, base: bool = False) -> Callable:
    """
    Register a function as a provider.

    Usage:
        @injectable
        def make_db(url: str) -> DB: ...

        @injectable(base=True)        # explicit base case for recursive types
        def empty_tree() -> Node: ...

    Also wraps with @trace() if attractor is importable.
    """
    def _wrap(fn: Callable) -> Callable:
        try:
            from attractor import trace as _trace
            fn = _trace()(fn)
        except ImportError:
            pass
        p = Provider.from_callable(fn)
        _GLOBAL_PROVIDERS.append(p)
        return fn

    if _fn is not None:           # called as @injectable (no parens)
        return _wrap(_fn)
    return _wrap                  # called as @injectable(base=True)


def extension_point(
    default_impl: Optional[Callable] = None,
    *,
    description: str = "",
) -> Callable:
    """
    Mark a provider as a library-defined extension point.

    Library authors use this to declare customization seams:

        @extension_point(description="Format pipeline output for display")
        def default_formatter(data: RawData) -> Formatter:
            return PlainTextFormatter(data)

    Users override it by registering any provider returning Formatter:

        @injectable
        def my_rich_formatter(data: RawData, config: Config) -> Formatter:
            "Rich coloured output for terminal display."
            return RichFormatter(data, config.theme)

    The container will prefer user-provided implementations over the
    default (lower name-score baseline), and will use runtime call-stack
    locality to choose among multiple user implementations.

    The extension point type is tagged so Container.describe() can
    highlight it separately.
    """
    def decorator(fn: Callable) -> Callable:
        fn._is_extension_point = True
        fn._extension_description = description or (inspect.getdoc(fn) or "")
        # register with lower priority: mark as default so user impls score higher
        fn._is_default_impl = True
        try:
            from attractor import trace as _trace
            fn = _trace()(fn)
        except ImportError:
            pass
        p = Provider.from_callable(fn)
        p._is_default_impl = True
        _GLOBAL_PROVIDERS.append(p)
        return fn

    if default_impl is not None:      # @extension_point (no parens)
        return decorator(default_impl)
    return decorator                  # @extension_point(description="...")


def tang(fn: Callable) -> Callable:
    """
    @tang — injectable + traced, nothing else needed.

    Combines dependency injection and phase-space tracing into a single
    annotation.  Every @tang function:

      • is registered as a typed provider — the container auto-wires its
        dependencies from type hints, choosing among multiple implementations
        via semantic similarity to the live call stack
      • is wrapped with attractor's @trace — every call appears in the
        phase-space engine (free energy, Lyapunov, conjugate shadow)

    No flags required:

      base cases   — auto-detected: if a provider for type T has no T
                     in its own parameters, it naturally grounds any cycle
      extension    — not a distinct concept: when multiple @tang functions
                     return the same type they simply compete semantically;
                     the one whose docstring best matches the call-site
                     context wins; no provider is special-cased
      description  — the docstring is the description; write it there

    Example
    ───────
        @tang
        def make_db(config: Config) -> DB:
            "Production database — connects to postgres."
            ...

        @tang
        def make_test_db(config: Config) -> DB:
            "In-memory SQLite database for testing."
            ...

        # from inside a test: make_test_db wins automatically
        # from inside a production pipeline: make_db wins

        @tang
        @dataclass
        class Connection:
            "Database connection config — url, pool size, timeouts."
            url: str
            worker_count: int
            timeout_seconds: int

        # constructed automatically from @tang primitive providers
    """
    if not inspect.isclass(fn):
        try:
            from attractor import trace as _trace
            fn = _trace()(fn)
        except ImportError:
            pass
    _GLOBAL_PROVIDERS.append(Provider.from_callable(fn))
    return fn


# ── Provider ──────────────────────────────────────────────────────────────────

@dataclass
class Provider:
    fn: Callable
    return_type: type
    params: dict             # param_name → type
    is_behavior: bool = False
    _vec: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_callable(
        cls,
        fn: Callable,
        is_behavior: bool = False,
    ) -> "Provider":
        # Classes (dataclasses, plain classes) — return type IS the class itself;
        # params come from __init__ type hints (excluding 'self' and 'return').
        if inspect.isclass(fn):
            try:
                hints = {k: v for k, v in get_type_hints(fn.__init__).items()
                         if k not in ("return", "self")}
            except Exception:
                hints = {k: v for k, v in getattr(fn.__init__, "__annotations__", {}).items()
                         if k not in ("return", "self")}
            return cls(fn=fn, return_type=fn, params=hints, is_behavior=is_behavior)

        # Functions — read hints normally; 'return' key is the return type.
        # Try get_type_hints first; fall back to __annotations__ directly
        # (needed when types are defined in local scope or lazy annotations
        # are not used — inject.py intentionally omits
        # `from __future__ import annotations` for runtime resolution).
        try:
            hints = dict(get_type_hints(fn))
        except Exception:
            hints = {}
            for k, v in getattr(fn, "__annotations__", {}).items():
                if isinstance(v, str):
                    try:
                        hints[k] = eval(v, getattr(fn, "__globals__", {}))
                    except Exception:
                        pass
                else:
                    hints[k] = v
        return_type = hints.pop("return", type(None))
        return cls(fn=fn, return_type=return_type, params=hints,
                   is_behavior=is_behavior)

    @property
    def name(self) -> str:
        return self.fn.__name__

    def embedding(self) -> np.ndarray:
        """Semantic vector: name + docstring + parameter names."""
        if self._vec is None:
            doc = inspect.getdoc(self.fn) or ""
            param_words = " ".join(self.params.keys())
            ret_name = getattr(self.return_type, "__name__", str(self.return_type))
            self._vec = _embed_text(f"{self.name} {doc} {param_words} {ret_name}")
        return self._vec

    def __repr__(self) -> str:
        params = ", ".join(
            f"{k}: {getattr(v, '__name__', str(v))}" for k, v in self.params.items()
        )
        ret = getattr(self.return_type, "__name__", str(self.return_type))
        flags = " [behavior]" if self.is_behavior else ""
        return f"Provider({self.name}({params}) -> {ret}{flags})"


# ── helpers ───────────────────────────────────────────────────────────────────

def _unwrap_list(t: Any) -> Optional[type]:
    """If t is list[X], return X.  Otherwise None."""
    if typing.get_origin(t) is list:
        args = typing.get_args(t)
        return args[0] if args else None
    return None


def _name_score(p: Provider, param_name: str) -> int:
    """Bonus score for name similarity (secondary to embedding)."""
    fn = p.name.lower()
    for prefix in ("make_", "get_", "build_", "create_", "new_"):
        fn = fn.removeprefix(prefix)
    tgt = param_name.lower()
    if fn == tgt:                          return 4
    if tgt in fn or fn in tgt:             return 2
    fn_w  = set(fn.split("_"))
    tgt_w = set(tgt.split("_"))
    return len(fn_w & tgt_w)


# ── Container ─────────────────────────────────────────────────────────────────

class Container:
    """
    Implicit dependency injection container with semantic provider selection.

    Resolution order for type T and parameter name N:
      1. Seeded value matching name N
      2. Seeded value matching type T
      3. Single registered provider → call it
      4. Multiple providers → select by semantic embedding cosine similarity
         against context (N + type_name + self._query)
      5. list[T] → collect every T provider
      6. Cycle detected → find base-case provider (no T in its deps) and
         use it to ground the recursive construction

    Instances cached by type after first construction (singleton by default).
    """

    def __init__(self, *, use_global: bool = True, cache: bool = True) -> None:
        self._providers: list[Provider] = []
        self._seeds_by_name: dict[str, Any] = {}
        self._seeds_by_type: dict[type, Any] = {}
        self._instance_cache: dict[type, Any] = {}
        self._do_cache = cache
        self._query: str = ""        # semantic selection context
        self._behaviors: list[tuple[str, list]] = []
        self._qdrant: Any = None     # (QdrantClient, collection_name) or None

        if use_global:
            for p in _GLOBAL_PROVIDERS:
                self._providers.append(p)

    # ── registration ──────────────────────────────────────────────────────────

    def register(self, *fns_or_providers: Any) -> "Container":
        """Register additional providers."""
        for item in fns_or_providers:
            if isinstance(item, Provider):
                self._providers.append(item)
            else:
                self._providers.append(Provider.from_callable(item))
        return self

    def seed(self, **kwargs: Any) -> "Container":
        """Provide root values by name (satisfies primitive / leaf deps)."""
        self._seeds_by_name.update(kwargs)
        return self

    def seed_value(self, type_: type, value: Any) -> "Container":
        """Provide a root value by type."""
        self._seeds_by_type[type_] = value
        if self._do_cache:
            self._instance_cache[type_] = value
        return self

    # ── semantic context ──────────────────────────────────────────────────────

    def context(self, query: str) -> "Container":
        """
        Set a free-text semantic context for provider selection.
        The query is embedded and used to score competing providers.

            c.context("fast low-latency streaming")
            writer = c.get(Writer)    # picks the fast provider
        """
        self._query = query
        return self

    # ── Qdrant integration ────────────────────────────────────────────────────

    def use_qdrant(
        self,
        client: Any,
        collection: str = "inject_providers",
    ) -> "Container":
        """
        Index all providers in Qdrant and use it for semantic selection.

            from qdrant_client import QdrantClient
            qc = QdrantClient(":memory:")
            c.use_qdrant(qc)
        """
        from qdrant_client.models import Distance, VectorParams, PointStruct
        self._qdrant = (client, collection)
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=VectorParams(size=_EMBED_DIM, distance=Distance.COSINE),
            )
        points = []
        for i, p in enumerate(self._providers):
            points.append(PointStruct(
                id=i,
                vector=p.embedding().tolist(),
                payload={"name": p.name, "idx": i},
            ))
        if points:
            client.upsert(collection, points=points)
        print(f"Indexed {len(points)} providers in Qdrant collection {collection!r}.")
        return self

    def _qdrant_select(
        self, candidates: list[Provider], query_vec: np.ndarray
    ) -> Provider:
        client, collection = self._qdrant
        # build a set of candidate names for filtering
        cand_names = {p.name for p in candidates}
        results = client.search(
            collection,
            query_vector=query_vec.tolist(),
            limit=len(candidates),
        )
        for hit in results:
            name = hit.payload["name"]
            if name in cand_names:
                return next(p for p in candidates if p.name == name)
        return candidates[0]   # fallback

    # ── runtime locality context ──────────────────────────────────────────────

    def _auto_context(self) -> str:
        """
        Derive a semantic selection context from the live execution state.

        Priority:
          1. Explicit self._query (set by c.context("..."))
          2. Active PhaseTrace — use the most recent traced function names
             as the context: the container knows *where in the program* it's
             being called from and picks the semantically nearest provider.
          3. Raw inspect.stack() — function names of the calling frames.

        This makes selection automatic and location-sensitive:
        a provider called from inside `parse_csv()` will naturally prefer
        the csv-flavoured implementation without any explicit instruction.
        """
        if self._query:
            return self._query

        # try PhaseTrace first — richer semantic signal
        try:
            from attractor import _active_trace, _get_stack
            if _active_trace is not None and _active_trace.records:
                stack_cis = set(_get_stack())
                recent = [
                    r for r in _active_trace.records[-20:]
                    if r.call_index in stack_cis or True
                ][-6:]
                if recent:
                    return " ".join(r.fn_name for r in recent)
        except Exception:
            pass

        # fall back to raw call stack (skip Container internals)
        skip = {"_resolve", "_call", "_select", "_auto_context",
                "get", "_collect", "wrapper", "async_wrapper"}
        frames = inspect.stack()
        names = [
            f.function for f in frames[2:12]
            if f.function not in skip and not f.function.startswith("_")
            and f.function != "<module>"
        ]
        return " ".join(names[:6])

    # ── semantic provider selection ───────────────────────────────────────────

    def _select(
        self,
        candidates: list[Provider],
        param_name: str,
        type_: type,
    ) -> Provider:
        """
        Choose among competing providers using semantic embedding.

        Score = cosine_similarity(provider_embedding, context_embedding)
               + small name_score bonus

        context = auto-derived from runtime call stack / active PhaseTrace,
                  overridden by explicit c.context("...") call.
        """
        if len(candidates) == 1:
            return candidates[0]

        type_name = getattr(type_, "__name__", str(type_))
        context = f"{param_name} {type_name} {self._auto_context()}"
        query_vec = _embed_text(context)

        if self._qdrant is not None:
            return self._qdrant_select(candidates, query_vec)

        scored = []
        for p in candidates:
            sim   = _cosine(query_vec, p.embedding())
            bonus = _name_score(p, param_name) * 0.05
            scored.append((sim + bonus, p))

        scored.sort(key=lambda x: x[0], reverse=True)
        top  = scored[0][0]
        best = [p for s, p in scored if abs(s - top) < 1e-4]

        if len(best) == 1:
            return best[0]

        raise AmbiguousProviderError(
            f"Tied providers for {type_name!r} (param: {param_name!r}):\n"
            + "\n".join(f"  {p}" for p in best)
            + "\nHint: add descriptive docstrings, or use c.context('...')."
        )

    # ── resolution ────────────────────────────────────────────────────────────

    def get(self, type_: type, *, name: str = "") -> Any:
        """
        Resolve and construct a value of the given type.
        For list[T], collects every registered T provider.
        """
        return self._resolve(type_, param_name=name, _visiting=frozenset())

    def _resolve(
        self,
        type_: Any,
        param_name: str,
        _visiting: frozenset,
    ) -> Any:
        # ── list[T] ───────────────────────────────────────────────────────────
        item_type = _unwrap_list(type_)
        if item_type is not None:
            return self._collect(item_type, _visiting)

        # ── cache ─────────────────────────────────────────────────────────────
        if self._do_cache and type_ in self._instance_cache:
            return self._instance_cache[type_]

        # ── seed by name ──────────────────────────────────────────────────────
        if param_name and param_name in self._seeds_by_name:
            return self._seeds_by_name[param_name]

        # ── seed by type ──────────────────────────────────────────────────────
        if type_ in self._seeds_by_type:
            return self._seeds_by_type[type_]

        candidates = [p for p in self._providers if p.return_type is type_]

        if not candidates:
            raise ResolutionError(
                f"No provider for {getattr(type_, '__name__', str(type_))!r}"
                f" (param: {param_name!r}).\n"
                f"  Registered types: "
                f"{[getattr(p.return_type,'__name__',str(p.return_type)) for p in self._providers]}\n"
                f"  Seeds: {list(self._seeds_by_name)}"
            )

        # ── cycle detection → base-case recursion ─────────────────────────────
        if type_ in _visiting:
            # Constructing T already — find a ground provider to break the cycle.
            # A provider is a natural base case if none of its parameter types
            # are in the current _visiting set (i.e. it doesn't depend on T
            # or anything else we're mid-constructing).  No flag needed.
            base_candidates = [
                p for p in candidates
                if not any(t in _visiting for t in p.params.values())
            ]
            if base_candidates:
                chosen = self._select(base_candidates, param_name, type_)
                result = self._call(chosen, _visiting)
                if self._do_cache:
                    self._instance_cache[type_] = result
                return result

            chain = " → ".join(
                getattr(t, "__name__", str(t)) for t in _visiting
            ) + f" → {getattr(type_, '__name__', str(type_))}"
            raise CircularDependencyError(
                f"Cycle detected: {chain}\n"
                f"No base case found.  Add a @tang provider for "
                f"{getattr(type_, '__name__', 'T')} with no {getattr(type_, '__name__', 'T')} "
                f"in its parameters."
            )

        chosen = self._select(candidates, param_name, type_)
        return self._call(chosen, _visiting | {type_})

    def _call(self, provider: Provider, _visiting: frozenset) -> Any:
        kwargs = {
            name: self._resolve(ptype, param_name=name, _visiting=_visiting)
            for name, ptype in provider.params.items()
        }
        result = provider.fn(**kwargs)
        if self._do_cache:
            self._instance_cache[provider.return_type] = result
        return result

    def _collect(self, item_type: type, _visiting: frozenset) -> list:
        providers = [p for p in self._providers if p.return_type is item_type]
        if not providers:
            raise ResolutionError(
                f"No providers for list[{getattr(item_type,'__name__',str(item_type))}]."
            )
        return [self._call(p, _visiting.copy()) for p in providers]

    # ── proof enumeration ────────────────────────────────────────────────────

    def enumerate_paths(
        self,
        type_: type,
        *,
        max_paths: int = 16,
    ) -> list[ProofPath]:
        """
        Return all valid construction paths for type_, ranked by cost.

        Each ProofPath is a distinct proof derivation — a different sequence
        of providers (constructors / inference rules) that yields type_.
        Multiple paths arise when competing providers exist at any step.

        Paths are ranked by:
            cost = depth - 0.5 * semantic_score   (lower = preferred)

        This mirrors the MDL free-energy objective in tang.py's DP solver:
        prefer short, context-coherent derivations over long, opaque ones.

        Example::

            paths = c.enumerate_paths(DatabaseSession)
            for p in paths:
                print(p.show())
        """
        paths: list[ProofPath] = []
        self._enum(
            type_=type_,
            param_name="",
            _visiting=frozenset(),
            _chain=[],
            _score=0.0,
            _depth=0,
            paths=paths,
            max_paths=max_paths,
        )
        paths.sort(key=lambda p: p.cost)
        return paths

    def _enum(
        self,
        type_: Any,
        param_name: str,
        _visiting: frozenset,
        _chain: list,
        _score: float,
        _depth: int,
        paths: list,
        max_paths: int,
    ) -> None:
        """
        DFS over the AND-OR proof tree.

        OR nodes  — multiple providers can produce type_; each is a branch.
        AND nodes — a provider's parameters must all be satisfied (greedy
                    sub-resolution keeps the search tractable).

        Complete paths (where every sub-dependency resolves successfully)
        are appended to `paths`.
        """
        if len(paths) >= max_paths:
            return

        # ── list[T]: single path (collect all T providers) ────────────────
        item_type = _unwrap_list(type_)
        if item_type is not None:
            try:
                val = self._collect(item_type, _visiting)
                paths.append(ProofPath(list(_chain), val, _depth, _score))
            except Exception:
                pass
            return

        # ── leaf: satisfied by seed (no further branching) ────────────────
        if param_name and param_name in self._seeds_by_name:
            paths.append(ProofPath(
                list(_chain), self._seeds_by_name[param_name], _depth, _score,
            ))
            return
        if type_ in self._seeds_by_type:
            paths.append(ProofPath(
                list(_chain), self._seeds_by_type[type_], _depth, _score,
            ))
            return

        candidates = [p for p in self._providers if p.return_type is type_]
        if not candidates:
            return  # dead end — this branch fails

        # cycle: restrict to base cases
        if type_ in _visiting:
            candidates = [
                p for p in candidates
                if not any(t in _visiting for t in p.params.values())
            ]
            if not candidates:
                return

        # score every candidate (OR node: each becomes a separate branch)
        type_name = getattr(type_, "__name__", str(type_))
        context   = f"{param_name} {type_name} {self._auto_context()}"
        query_vec = _embed_text(context)

        for p in candidates:
            if len(paths) >= max_paths:
                return
            sim   = _cosine(query_vec, p.embedding())
            bonus = _name_score(p, param_name) * 0.05
            new_score = _score + sim + bonus
            new_chain = _chain + [p]

            # AND node: satisfy all of p's parameters greedily, then record
            try:
                kwargs = {}
                for pname, ptype in p.params.items():
                    kwargs[pname] = self._resolve(
                        ptype, param_name=pname,
                        _visiting=_visiting | {type_},
                    )
                result = p.fn(**kwargs)
                if self._do_cache:
                    self._instance_cache[p.return_type] = result
                paths.append(ProofPath(
                    providers=new_chain,
                    result=result,
                    depth=_depth + 1,
                    semantic_score=new_score,
                ))
            except Exception:
                pass  # this branch is invalid; skip

    # ── synthesize (signature-only heredoc) ──────────────────────────────────

    def synthesize(
        self,
        signature: str,
        tests: list = None,
    ) -> Callable:
        """
        Synthesize a function implementation from its signature alone.

        Write the function header and docstring — leave the body empty (``...``
        or omit it entirely).  The container assembles an implementation by
        treating the parameters as seeds and resolving the return type through
        its registered providers.

        The synthesized callable IS the proof that the return type is
        constructible from the given parameter types::

            @injectable
            def filter_items(items: list[str], n: int) -> list[str]:
                "Keep the first n items."
                return items[:n]

            @injectable
            def uppercase_items(items: list[str]) -> list[str]:
                "Uppercase every string."
                return [s.upper() for s in items]

            process = c.synthesize('''
                def process(items: list[str], n: int) -> list[str]:
                    "Filter to top N items then uppercase them."
            ''', tests=[({'items': ['a', 'b'], 'n': 1}, ['A'])])

        If ``tests`` are provided they must all pass for the function to be
        returned; otherwise ``BehaviorTestError`` is raised.
        """
        tests = tests or []
        code = textwrap.dedent(signature).strip()

        # parse; accept body-less forms (just a stub or docstring)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # try wrapping in a minimal body
            tree = ast.parse(code + "\n    ...")

        fn_defs = [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if not fn_defs:
            raise BehaviorTestError("synthesize: no function definition found.")
        if len(fn_defs) > 1:
            raise BehaviorTestError(
                f"synthesize: expected 1 function, found: {[n.name for n in fn_defs]}"
            )

        fn_def = fn_defs[0]
        fn_name = fn_def.name

        # build a namespace from all registered return types so that
        # annotation strings like "list[str]" resolve correctly
        ns: dict = {
            "list": list, "dict": dict, "set": set, "tuple": tuple,
            "str": str, "int": int, "float": float, "bool": bool, "bytes": bytes,
            "Any": Any, "Optional": Optional,
        }
        for p in self._providers:
            rt = p.return_type
            name = getattr(rt, "__name__", None)
            if name:
                ns[name] = rt

        # extract param annotations and return annotation
        param_types: dict[str, Any] = {}
        for arg in fn_def.args.args:
            if arg.annotation and not isinstance(arg.annotation, ast.Constant):
                try:
                    param_types[arg.arg] = eval(
                        ast.unparse(arg.annotation), ns
                    )
                except Exception:
                    param_types[arg.arg] = Any

        return_annotation: Any = type(None)
        if fn_def.returns:
            try:
                return_annotation = eval(ast.unparse(fn_def.returns), ns)
            except Exception:
                return_annotation = type(None)

        # capture a snapshot of the current providers
        provider_snapshot = list(self._providers)
        seeds_name = dict(self._seeds_by_name)
        seeds_type = dict(self._seeds_by_type)
        do_cache    = self._do_cache
        query       = self._query

        def _synthesized(**kwargs: Any) -> Any:
            sub = Container(use_global=False, cache=False)
            sub._providers    = provider_snapshot
            sub._query        = query
            # Seed call arguments by NAME only — not by type.
            # Seeding by type would short-circuit provider resolution when a
            # parameter type matches the return type (e.g. `list → ... → list`).
            # Name-based seeding lets providers pick them up via param names.
            for k, v in kwargs.items():
                sub._seeds_by_name[k] = v
            # seed container-level seeds not overridden by kwargs
            for k, v in seeds_name.items():
                sub._seeds_by_name.setdefault(k, v)
            for t, v in seeds_type.items():
                sub._seeds_by_type.setdefault(t, v)
            return sub._resolve(return_annotation, param_name="", _visiting=frozenset())

        _synthesized.__name__ = fn_name
        _synthesized.__doc__  = ast.get_docstring(fn_def) or ""

        # run tests
        failures = []
        for i, (kwargs, expected) in enumerate(tests):
            try:
                result = _synthesized(**kwargs)
                ok = expected(result) if callable(expected) else result == expected
                if not ok:
                    failures.append(f"  test {i}: got {result!r}, expected {expected!r}")
            except Exception as e:
                failures.append(f"  test {i}: raised {e!r}")
        if failures:
            raise BehaviorTestError(
                f"Synthesized {fn_name!r} failed:\n" + "\n".join(failures)
            )

        n_tests = len(tests)
        print(f"Synthesized {fn_name!r}"
              + (f" ({n_tests} test{'s' if n_tests != 1 else ''} passed)." if tests else "."))
        return _synthesized

    # ── behavior-driven heredocs ───────────────────────────────────────────────

    def add_behavior(
        self,
        code: str,
        tests: list = None,
        *,
        name: Optional[str] = None,
    ) -> "Container":
        """
        Register new functionality from a Python code string.

        The code must define exactly one function.
        Tests: list of (kwargs_dict, expected_or_predicate) pairs.
        Function is only registered if all tests pass.

            c.add_behavior(
                \"""
                def summarize(items: list[str], max_len: int = 100) -> str:
                    return ", ".join(items)[:max_len]
                \""",
                tests=[
                    ({"items": ["a","b","c"]},         "a, b, c"),
                    ({"items": ["x"]*50, "max_len": 5}, lambda r: len(r) <= 5),
                ]
            )
        """
        tests = tests or []
        code = textwrap.dedent(code).strip()

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise BehaviorTestError(f"Syntax error in behavior: {e}") from e

        fn_defs = [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if not fn_defs:
            raise BehaviorTestError("No function definition found.")
        if len(fn_defs) > 1:
            raise BehaviorTestError(
                f"Expected 1 function, found: {[n.name for n in fn_defs]}"
            )

        fn_name = fn_defs[0].name
        ns: dict = {}
        try:
            exec(compile(tree, "<behavior>", "exec"), ns)
        except Exception as e:
            raise BehaviorTestError(f"Error executing behavior: {e}") from e

        fn = ns[fn_name]

        failures = []
        for i, (kwargs, expected) in enumerate(tests):
            try:
                result = fn(**kwargs)
                ok = expected(result) if callable(expected) else result == expected
                if not ok:
                    failures.append(f"  test {i}: got {result!r}, expected {expected!r}")
            except Exception as e:
                failures.append(f"  test {i}: raised {e!r}")
        if failures:
            raise BehaviorTestError(
                f"Behavior {fn_name!r} failed:\n" + "\n".join(failures)
            )

        try:
            from attractor import trace as _trace
            fn = _trace()(fn)
        except ImportError:
            pass

        self._behaviors.append((code, tests))
        p = Provider.from_callable(fn, is_behavior=True)
        self._providers.append(p)

        n_tests = len(tests)
        print(f"Behavior {fn_name!r} registered"
              + (f" ({n_tests} test{'s' if n_tests != 1 else ''} passed)." if tests else "."))
        return self

    # ── introspection ─────────────────────────────────────────────────────────

    def describe(self) -> None:
        print(f"\n── Container ({'cached' if self._do_cache else 'factory'}) ──")
        by_type: dict = {}
        for p in self._providers:
            t = getattr(p.return_type, "__name__", str(p.return_type))
            by_type.setdefault(t, []).append(p)
        for t, providers in sorted(by_type.items()):
            if len(providers) == 1:
                print(f"  {providers[0]}")
            else:
                print(f"  {t}  ({len(providers)} providers):")
                for p in providers:
                    print(f"    {p}")
        if self._seeds_by_name:
            print(f"  seeds: {list(self._seeds_by_name)}")
        if self._instance_cache:
            print(f"  cached: {[getattr(t,'__name__',str(t)) for t in self._instance_cache]}")
        if self._query:
            print(f"  context: {self._query!r}")


# ── demo ──────────────────────────────────────────────────────────────────────

def demo() -> None:
    print("══ inject.py demo ══════════════════════════════════════════════\n")

    # ── types ─────────────────────────────────────────────────────────────────
    class Config:
        def __init__(self, env: str): self.env = env
        def __repr__(self): return f"Config({self.env!r})"

    class DB:
        def __init__(self, url: str): self.url = url
        def __repr__(self): return f"DB({self.url!r})"

    class Writer:
        def __init__(self, name: str, db: DB):
            self.name = name; self.db = db
        def write(self, msg: str):
            print(f"    [{self.name}→{self.db.url}] {msg}")
        def __repr__(self): return f"Writer({self.name})"

    class Node:
        def __init__(self, value, child=None):
            self.value = value; self.child = child
        def __repr__(self):
            return f"Node({self.value}, {self.child!r})"

    # ── providers ─────────────────────────────────────────────────────────────
    def make_config(env: str) -> Config:
        return Config(env)

    def make_db(config: Config) -> DB:
        return DB(url=f"sqlite:///{config.env}.db")

    def make_csv_writer(db: DB) -> Writer:
        "Writes data as comma-separated values. Fast sequential output."
        return Writer("csv", db)

    def make_json_writer(db: DB) -> Writer:
        "Writes data as structured JSON. Rich typed fields."
        return Writer("json", db)

    def make_binary_writer(db: DB) -> Writer:
        "Writes raw binary. Minimal overhead, maximum throughput."
        return Writer("binary", db)

    # recursive Node providers
    def leaf_node() -> Node:
        "Empty leaf node. Base case for recursive tree construction."
        return Node(None)

    def make_node(value: int, child: Node) -> Node:
        "Constructs a tree node wrapping a value with a child subtree."
        return Node(value, child)

    # ── A: basic composition ──────────────────────────────────────────────────
    print("── A: basic composition ─────────────────────────────────────────")
    c = Container(use_global=False)
    c.register(make_config, make_db, make_csv_writer)
    c.seed(env="staging")
    writer = c.get(Writer)
    print(f"  resolved: {writer}")
    writer.write("hello world")

    # ── B: list[T] collection ────────────────────────────────────────────────
    print("\n── B: list[T] collection ────────────────────────────────────────")
    c2 = Container(use_global=False, cache=False)
    c2.register(make_config, make_db, make_csv_writer, make_json_writer, make_binary_writer)
    c2.seed(env="prod")
    writers = c2.get(list[Writer])
    print(f"  all writers: {writers}")
    for w in writers:
        w.write("broadcast message")

    # ── C: semantic selection ─────────────────────────────────────────────────
    print("\n── C: semantic selection ────────────────────────────────────────")
    c3 = Container(use_global=False, cache=False)
    c3.register(make_config, make_db, make_csv_writer, make_json_writer, make_binary_writer)
    c3.seed(env="dev")

    for query, expected_hint in [
        ("comma separated values fast sequential", "csv"),
        ("structured rich json typed",              "json"),
        ("raw binary throughput minimal",           "binary"),
    ]:
        c3.context(query)
        w = c3.get(Writer)
        match = "✓" if expected_hint in w.name else "?"
        print(f"  context={repr(query)[:40]:<42}  → {w}  {match}")

    # ── D: recursive construction (cycle as fixed point) ──────────────────────
    print("\n── D: recursive construction ────────────────────────────────────")
    c4 = Container(use_global=False, cache=False)
    c4.register(make_node)
    c4.register(leaf_node)    # natural base: no Node dep → auto-detected as ground
    c4.seed(value=42)
    node = c4.get(Node)
    print(f"  resolved: {node}")

    # ── E: behavior-driven heredoc ────────────────────────────────────────────
    print("\n── E: behavior heredoc ──────────────────────────────────────────")
    c5 = Container(use_global=False, cache=False)
    c5.register(make_config, make_db)
    c5.seed(env="test")
    c5.add_behavior(
        """
        def summarize(items: list, max_len: int = 80) -> str:
            return (", ".join(str(x) for x in items))[:max_len]
        """,
        tests=[
            ({"items": ["a", "b", "c"]},          "a, b, c"),
            ({"items": list(range(20)), "max_len": 10}, lambda r: len(r) <= 10),
        ],
    )
    # call it directly via describe
    c5.describe()

    # ── F: attractor tracing integration ─────────────────────────────────────
    print("\n── F: tracing integration ───────────────────────────────────────")
    try:
        from attractor import PhaseTrace
        pt = PhaseTrace()
        c6 = Container(use_global=False, cache=False)
        c6.register(make_config, make_db, make_csv_writer, make_json_writer)
        c6.seed(env="traced")
        with pt.session():
            c6.context("comma separated")
            c6.get(Writer)
            c6.context("json structured")
            c6.get(Writer)
        print(f"  Traced {len(pt.records)} provider calls.")
        fn_names = sorted(set(r.fn_name for r in pt.records))
        print(f"  Functions in phase space: {fn_names}")
        if len(pt.records) >= 3:
            pt.annotate_conjugate()
            pt.describe_conjugate(top_n=5)
    except Exception as e:
        print(f"  (skipped: {e})")

    # ── G: @tang — unified decorator (injectable + traced + extension point) ──
    print("\n── G: @tang unified decorator ───────────────────────────────────")

    class Report:
        def __init__(self, content: str): self.content = content
        def __repr__(self): return f"Report({self.content[:30]!r})"

    class ReportData:
        def __init__(self, rows: list): self.rows = rows

    class Formatter:
        def __init__(self, name: str): self.name = name
        def render(self, data: ReportData) -> Report:
            return Report(f"[{self.name}] " + str(data.rows))
        def __repr__(self): return f"Formatter({self.name})"

    # library author: ships a default that users can silently override
    @tang
    def default_formatter(data: ReportData) -> Formatter:
        "Plain text formatter. Simple default, no extra dependencies."
        return Formatter("plain")

    # library pipeline — just declares its types, asks the container
    @tang
    def build_report(data: ReportData, formatter: Formatter) -> Report:
        "Build a report from data using the current formatter."
        return formatter.render(data)

    # user: drops in specialised implementations — no registration call needed
    @tang
    def csv_report_formatter(data: ReportData) -> Formatter:
        "CSV formatted report. Comma separated rows for spreadsheet export."
        return Formatter("csv")

    @tang
    def html_report_formatter(data: ReportData) -> Formatter:
        "HTML formatted report. Rich markup with tables and styling."
        return Formatter("html")

    clib = Container(cache=False)
    sample_data = ReportData(rows=[1, 2, 3])
    clib.seed_value(ReportData, sample_data)

    print("  Same container, different call-site locality → different formatter:")
    for caller_ctx, hint in [
        ("csv spreadsheet comma export",  "csv"),
        ("html page web markup styled",   "html"),
    ]:
        clib.context(caller_ctx)
        report = clib.get(Report)
        match = "✓" if hint in report.content.lower() else "?"
        print(f"    context={repr(caller_ctx):<40} → {report}  {match}")

    # library default wins when the context matches its docstring best
    clib2 = Container(use_global=False, cache=False)
    clib2.register(default_formatter, build_report)
    clib2.seed_value(ReportData, sample_data)
    clib2.context("plain text simple minimal output")
    report2 = clib2.get(Report)
    match2 = "✓" if "plain" in report2.content.lower() else "?"
    print(f"    context='plain text simple minimal'                   → {report2}  {match2}")

    print()
    print("  Every @tang function above is also traced in the phase-space engine.")
    print("  The injection graph and the attractor manifold are the same trace.")

    # ── H: dataclass auto-construction from primitive providers ───────────────
    print("\n── H: dataclass from primitives ─────────────────────────────────")
    from dataclasses import dataclass as dc

    @tang
    def db_url() -> str:
        "Postgres connection URL for the main database cluster."
        return "postgres://localhost/mydb"

    @tang
    def worker_count() -> int:
        "Number of parallel worker threads for the task queue."
        return 4

    @tang
    def timeout_seconds() -> int:
        "Request timeout in seconds for outbound HTTP calls."
        return 30

    @tang
    @dc
    class Connection:
        "Database connection config — url, pool size, and timeout."
        url: str
        worker_count: int
        timeout_seconds: int

    ch = Container(cache=False)
    conn = ch.get(Connection)
    print(f"  {conn}")
    assert conn.url == "postgres://localhost/mydb"
    assert conn.worker_count == 4
    assert conn.timeout_seconds == 30
    print("  ✓ all fields resolved from @tang primitive providers")



