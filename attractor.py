#!.venv/bin/python
"""
attractor.py — Phase-Space Tracer for Python Call Stacks

The KDE-derived density field functions as a conjugate shadow manifold:
each frame visit deposits latent structural charge into an invisible field
U(x) = -log ρ(x).  Free energy makes this hidden organisation dynamically
visible.  Bifurcation detects when basin structure reorganises; backward
attribution traces where latent charge propagated through ancestry; and a
Kuramoto-style order parameter measures when distributed execution phases
become coherent.  The "lightning bolt" is the joint event where hidden
charge, causal propagation, and phase synchronisation cross a critical
threshold simultaneously.

──────────────────────────────────────────────────────────────────────────
API

  @trace        — instrument any function; captures frame, depth, locals,
                  timing, parent call index, and birth time
  PhaseTrace    — accumulates TraceRecords; all analysis lives here

  Core measurements
    .to_matrix(weights)          multi-view feature matrix  (N × 16)
    .lyapunov_spectrum()         per-frame local divergence rate λ
    .causal_attribution(signal)  backward credit propagation (backprop)
    .order_parameter_series()    Kuramoto r(t) phase coherence
    .criticality_index()         joint lightning-bolt detector

  Visualisations
    .plot()                      PCA / UMAP / t-SNE scatter
    .plot_energy()               KDE free energy landscape U(x)
    .plot_free_energy(T)         F = U − T·S with centroid wells
    .plot_bifurcation_diagram()  basin merging vs temperature
    .plot_self_boundary(T)       Sobel separatrix + Lyapunov + edge proximity
    .plot_persistence()          0D persistent homology fingerprint
    .plot_trajectories()         particle physics arrows (K, U, H)
    .plot_hamiltonian()          H = K + U over execution time
    .plot_attribution()          causal leverage map
    .plot_phase_sync()           Kuramoto phase geometry + r(t)
    .plot_criticality()          joint criticality index C(t)

Vector layout (16 dims, 4 views × 4):
  struct:   [depth, n_locals, duration, call_idx]
  source:   [src_e0..e3]   4-dim PCA of source n-gram embedding
  temporal: [call_idx, depth_delta, visit_rank, inter_call_gap]
  arg:      [n_args, mean, std, type_diversity]
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import math
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Optional

import numpy as np

from conjugate import ConjugateStack, ConjugateFrame as _ConjugateFrame


# ── global tracer state ────────────────────────────────────────────────────────
# _depth and _call_index_stack are ContextVars so each asyncio Task gets its own
# copy — coroutines that interleave at await points never corrupt each other's
# call stack.  _call_index is a shared monotonic counter (safe in a single-
# threaded event loop; increment is non-blocking).

_depth_var: contextvars.ContextVar[int] = contextvars.ContextVar("_depth", default=0)
_stack_var: contextvars.ContextVar[list] = contextvars.ContextVar("_call_index_stack")
_call_index: int = 0
_call_counts: dict[str, int] = {}
_active_trace: Optional["PhaseTrace"] = None
_source_cache: dict[str, str] = {}      # fn_name → source text


def _get_stack() -> list[int]:
    """Return the per-context call-index stack, initialising if needed."""
    try:
        return _stack_var.get()
    except LookupError:
        s: list[int] = []
        _stack_var.set(s)
        return s


def set_trace(pt: "PhaseTrace") -> None:
    global _active_trace
    _active_trace = pt


# ── TraceRecord ────────────────────────────────────────────────────────────────

@dataclass
class TraceRecord:
    fn_name: str
    depth: int
    call_index: int
    args_snapshot: dict[str, Any]
    parent_name: str
    parent_call_index: int    # call_index of the calling frame (-1 = root)
    t_start: float            # absolute perf_counter birth time
    duration_ms: float
    return_value: Any
    overflowed: bool
    max_depth: int


# ── @trace decorator ───────────────────────────────────────────────────────────

def trace(max_depth: int = 64) -> Callable:
    """
    Decorator factory. Works on both regular and async functions.

        @trace()
        def fib(n): ...

        @trace()
        async def fetch(url): ...

        @trace(max_depth=20)
        async def agent_step(state): ...

    Pair with a PhaseTrace session:

        pt = PhaseTrace()
        with pt.session():          # sync
            fib(10)

        async with pt.asession():   # async — safe across await points
            await fetch("https://...")

    Or use the legacy set_trace() for scripts:

        set_trace(pt)
        fib(10)
    """
    def decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        try:
            _source_cache[fn.__name__] = inspect.getsource(fn)
        except (OSError, TypeError):
            _source_cache[fn.__name__] = fn.__name__

        def _enter(args, kwargs):
            """Shared entry logic. Returns (call_idx, entry_depth, snapshot, parent_ci, parent_name, t0, _cf)."""
            global _call_index
            _call_index += 1
            call_idx = _call_index
            _call_counts[fn.__name__] = _call_counts.get(fn.__name__, 0) + 1

            cstack = _get_stack()
            parent_call_idx = cstack[-1] if cstack else -1

            frame_stack = inspect.stack()
            parent_name = frame_stack[1].function if len(frame_stack) > 1 else "<root>"

            try:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                snapshot = dict(bound.arguments)
            except Exception:
                snapshot = {}

            entry_depth = _depth_var.get()
            _depth_var.set(entry_depth + 1)
            overflowed = entry_depth >= max_depth

            t0 = time.perf_counter()
            cstack.append(call_idx)

            _cf = None
            if _active_trace is not None:
                _cf = _active_trace.conjugate.push(
                    fn.__name__, snapshot, label=fn.__name__, energy=1.0,
                )
                _cf.call_index = call_idx

            return call_idx, entry_depth, snapshot, parent_call_idx, parent_name, t0, _cf, overflowed

        def _exit(call_idx, entry_depth, snapshot, parent_call_idx, parent_name,
                  t0, _cf, overflowed, result):
            """Shared exit logic — record the trace."""
            _get_stack().pop()
            _depth_var.set(entry_depth)

            duration_ms = (time.perf_counter() - t0) * 1000.0

            if _cf is not None and not _cf.overflowed:
                _cf.energy = 1.0 / (1.0 + math.log1p(duration_ms))
                _active_trace.conjugate.pop()

            rec = TraceRecord(
                fn_name=fn.__name__,
                depth=entry_depth,
                call_index=call_idx,
                args_snapshot=snapshot,
                parent_name=parent_name,
                parent_call_index=parent_call_idx,
                t_start=t0,
                duration_ms=duration_ms,
                return_value=result if not overflowed else None,
                overflowed=overflowed,
                max_depth=max_depth,
            )
            if _active_trace is not None:
                _active_trace.record(rec, _cf)

        if inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def async_wrapper(*args, **kwargs):
                state = _enter(args, kwargs)
                call_idx, entry_depth, snapshot, parent_call_idx, parent_name, t0, _cf, overflowed = state
                try:
                    result = await fn(*args, **kwargs)
                except Exception:
                    _get_stack().pop()
                    _depth_var.set(entry_depth)
                    raise
                _exit(call_idx, entry_depth, snapshot, parent_call_idx, parent_name,
                      t0, _cf, overflowed, result)
                return result
            return async_wrapper

        @wraps(fn)
        def sync_wrapper(*args, **kwargs):
            state = _enter(args, kwargs)
            call_idx, entry_depth, snapshot, parent_call_idx, parent_name, t0, _cf, overflowed = state
            try:
                result = fn(*args, **kwargs)
            except Exception:
                _get_stack().pop()
                _depth_var.set(entry_depth)
                raise
            _exit(call_idx, entry_depth, snapshot, parent_call_idx, parent_name,
                  t0, _cf, overflowed, result)
            return result
        return sync_wrapper

    return decorator


# ── semantic source embedding ──────────────────────────────────────────────────

_EMBED_DIM = 256
_src_embed_cache: dict[str, np.ndarray] = {}  # fn_name → 256-dim L2-normed vec


def _embed_source(fn_name: str) -> np.ndarray:
    """
    Character bigram+trigram feature hash of function source → 256-dim L2-normed vector.
    Falls back to fn_name alone if source was unavailable.
    Cached per function name.
    """
    if fn_name in _src_embed_cache:
        return _src_embed_cache[fn_name]
    text = _source_cache.get(fn_name, fn_name).lower()
    vec = np.zeros(_EMBED_DIM, dtype=np.float32)
    for n in (2, 3):
        for i in range(len(text) - n + 1):
            gram = text[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16) % _EMBED_DIM
            vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    _src_embed_cache[fn_name] = vec
    return vec


def _project_source_embeds(fn_names: list[str], k: int = 4) -> dict[str, np.ndarray]:
    """
    PCA-project the 256-dim source embeddings of all known functions down to k dims.
    Returns fn_name → k-dim vector.  Pads with zeros if fewer than k components exist.
    """
    vecs = np.stack([_embed_source(n) for n in fn_names])  # (M, 256)
    if vecs.shape[0] < 2:
        out = np.zeros((vecs.shape[0], k), dtype=np.float32)
        out[:, :min(k, vecs.shape[1])] = vecs[:, :min(k, vecs.shape[1])]
        return {n: out[i] for i, n in enumerate(fn_names)}
    centered = vecs - vecs.mean(axis=0)
    n_components = min(k, vecs.shape[0], vecs.shape[1])
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ Vt[:n_components].T   # (M, n_components)
    # scale to ~[-1, 1] per column
    scale = np.abs(projected).max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    projected /= scale
    # pad to k dims if needed
    if n_components < k:
        pad = np.zeros((projected.shape[0], k - n_components), dtype=np.float32)
        projected = np.concatenate([projected, pad], axis=1)
    return {n: projected[i] for i, n in enumerate(fn_names)}


def _encode_locals(snapshot: dict[str, Any]) -> tuple[float, float, float]:
    """(n_locals_norm, mean, std) from args snapshot."""
    n = len(snapshot)
    vals = []
    for v in snapshot.values():
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            vals.append((hash(str(v)) % 10_000) / 10_000.0)
    if not vals:
        return 0.0, 0.0, 0.0
    arr = np.array(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr)) if len(arr) > 1 else 0.0
    return min(n / 8.0, 1.0), float(np.tanh(mean / 100.0)), float(np.tanh(std / 100.0))


def to_vector(rec: TraceRecord, total_calls: int = 1,
              src_proj: Optional[dict[str, np.ndarray]] = None) -> np.ndarray:
    """
    Encode a TraceRecord as a 10-dim float vector:
      [depth_norm, n_locals_norm, locals_mean, locals_std,
       duration_log_norm, call_index_norm,
       src_e0, src_e1, src_e2, src_e3]

    src_proj: pre-computed PCA projection of source embeddings (fn_name → 4-dim).
              Pass None to use raw first-4 dims (e.g. during incremental recording).
    """
    depth_norm = min(rec.depth / rec.max_depth, 1.0)
    n_loc, loc_mean, loc_std = _encode_locals(rec.args_snapshot)
    dur_log = math.log1p(rec.duration_ms) / 10.0
    call_norm = rec.call_index / max(total_calls, 1)

    if src_proj is not None and rec.fn_name in src_proj:
        src_e = src_proj[rec.fn_name]
    else:
        src_e = _embed_source(rec.fn_name)[:4]

    return np.array([depth_norm, n_loc, loc_mean, loc_std,
                     dur_log, call_norm,
                     src_e[0], src_e[1], src_e[2], src_e[3]], dtype=np.float32)


# ── SelfCentroid ──────────────────────────────────────────────────────────────

@dataclass
class SelfCentroid:
    """
    An autonomous basin in execution phase space.

    Each function's frames are treated as a self-organizing body with its own:
      center      — mean position (2D projected)
      temperature — variance of the basin (intrinsic thermal spread)
      mass        — frame count (gravitational strength)

    The gravitational potential well this centroid exerts at point x:
      V(x) = −mass · exp(−‖x − center‖² / (2 · temperature))

    Superposition of all centroid wells gives the total mean-field potential.
    Self-consistent: centroids generate the field that shapes the basin
    that generates the centroid.
    """
    fn_name: str
    center: np.ndarray      # (2,) in projected space
    temperature: float      # variance — intrinsic thermal energy of this basin
    mass: float             # number of frames

    def potential(self, x: np.ndarray) -> float:
        """Gravitational potential well at point x. More negative = deeper well."""
        d2 = float(np.dot(x - self.center, x - self.center))
        return -self.mass * math.exp(-d2 / (2.0 * max(self.temperature, 1e-9)))

    def merge_radius(self) -> float:
        """Distance within which another centroid is absorbed at this temperature."""
        return math.sqrt(2.0 * self.temperature)


# ── Particle ──────────────────────────────────────────────────────────────────

@dataclass
class Particle:
    """
    A stack frame treated as a particle in execution phase space.

    Physics analogy:
      birth / decay  — function entry / return
      position       — embedding vector (16-dim)
      velocity       — displacement from parent position / lifetime
      mass           — call depth (deeper = heavier)
      kinetic energy — ½ · mass · ||velocity||²
      potential energy — −log KDE(position) from the density landscape
      Hamiltonian    — K + U (total execution energy at this frame)
      lifetime       — duration_ms (stability of this frame)
      half_life      — median lifetime across all frames of same function
    """
    record: TraceRecord
    position: np.ndarray      # 16-dim embedding
    velocity: np.ndarray      # displacement parent→self / lifetime (zeros for roots)
    mass: float               # depth + 1  (avoid zero mass at root)
    kinetic_energy: float     # ½ · mass · ||v||²
    potential_energy: float   # −log KDE  (filled in by PhaseTrace.to_particles)
    hamiltonian: float        # K + U
    parent_idx: int           # index into PhaseTrace.records (-1 = no parent)

    @property
    def lifetime(self) -> float:
        return self.record.duration_ms

    @property
    def fn_name(self) -> str:
        return self.record.fn_name


# ── PhaseTrace ────────────────────────────────────────────────────────────────

class PhaseTrace:
    """
    Accumulates TraceRecords from instrumented executions.

    Each frame is kept as four independent view vectors — no early collapse:
      struct   [depth, n_locals, duration, call_idx]          — execution structure
      source   [src_e0..e3] PCA of source n-gram embedding    — what the code is
      temporal [call_idx, depth_delta, visit_rank, gap_log]   — when / sequence
      arg      [n_args, mean, std, type_diversity]            — data flowing through

    Energy:  E(a, b, w) = Σ_v  w_v · ||view_v(a) − view_v(b)||²
    Collapse happens only at query/plot time, driven by the weight operator.

    Usage:
        pt = PhaseTrace()
        set_trace(pt)
        run_your_program()
        pt.plot("trace.png")
        pt.query("fib", top_k=5, weights={"source": 1.0})
    """

    # ── view names and their column slices in the concatenated matrix ─────────
    VIEW_DIMS = {"struct": 4, "source": 4, "temporal": 4, "arg": 4}  # 16-dim total

    def __init__(self) -> None:
        self.records: list[TraceRecord] = []
        self.shadow: list[_ConjugateFrame] = []    # paired with records
        self.conjugate: ConjugateStack = ConjugateStack(max_depth=128, verbose=False)

    def record(self, rec: TraceRecord, cf: Optional[_ConjugateFrame] = None) -> None:
        self.records.append(rec)
        self.shadow.append(cf)  # None for overflowed or root frames

    # ── session context managers ───────────────────────────────────────────────

    @contextmanager
    def session(self):
        """
        Sync context manager. The simplest way to use the tracer:

            pt = PhaseTrace()
            with pt.session():
                fib(20)
                inorder(build_tree())
            pt.plot("trace.png")
        """
        set_trace(self)
        try:
            yield self
        finally:
            set_trace(None)

    @asynccontextmanager
    async def asession(self):
        """
        Async context manager. Safe across await points — each asyncio Task
        gets its own _depth and call-index stack via contextvars:

            pt = PhaseTrace()
            async with pt.asession():
                await fetch_data()
                await agent_step(state)
            pt.plot("trace.png")

        Multiple concurrent tasks each trace independently; all records
        accumulate into this single PhaseTrace (thread-safe for asyncio's
        single-threaded event loop).
        """
        set_trace(self)
        try:
            yield self
        finally:
            set_trace(None)

    # ── view matrix builders ───────────────────────────────────────────────────

    def _struct_matrix(self) -> np.ndarray:
        """(N, 4): [depth_norm, n_locals_norm, duration_log, call_idx_norm]"""
        n = len(self.records)
        rows = []
        for r in self.records:
            n_loc, _, _ = _encode_locals(r.args_snapshot)
            rows.append([
                min(r.depth / r.max_depth, 1.0),
                n_loc,
                math.log1p(r.duration_ms) / 10.0,
                r.call_index / max(n, 1),
            ])
        return np.array(rows, dtype=np.float32)

    def _source_matrix(self) -> np.ndarray:
        """(N, 4): PCA-projected semantic source embedding per function."""
        fn_names = list({r.fn_name for r in self.records})
        src_proj = _project_source_embeds(fn_names, k=4)
        return np.array([src_proj[r.fn_name] for r in self.records], dtype=np.float32)

    def _temporal_matrix(self) -> np.ndarray:
        """(N, 4): [call_idx_norm, depth_delta_norm, visit_rank_norm, inter_call_gap_log]"""
        n = len(self.records)
        visit_order: dict[str, int] = {}
        visit_rank = []
        for r in self.records:
            c = visit_order.get(r.fn_name, 0)
            visit_order[r.fn_name] = c + 1
            visit_rank.append(c)
        max_visit = max(visit_rank) if visit_rank else 1

        rows = []
        prev_t = 0.0
        for i, r in enumerate(self.records):
            gap = math.log1p(abs(r.duration_ms - prev_t)) / 10.0 if i > 0 else 0.0
            prev_t = r.duration_ms
            prev_depth = self.records[i - 1].depth if i > 0 else r.depth
            depth_delta = (r.depth - prev_depth) / r.max_depth
            rows.append([
                r.call_index / max(n, 1),
                float(np.tanh(depth_delta)),
                visit_rank[i] / max(max_visit, 1),
                gap,
            ])
        return np.array(rows, dtype=np.float32)

    def _arg_matrix(self) -> np.ndarray:
        """(N, 4): [n_args_norm, args_mean, args_std, type_diversity]"""
        rows = []
        for r in self.records:
            n_loc, loc_mean, loc_std = _encode_locals(r.args_snapshot)
            types = {type(v).__name__ for v in r.args_snapshot.values()}
            type_div = min(len(types) / 4.0, 1.0)
            rows.append([n_loc, loc_mean, loc_std, type_div])
        return np.array(rows, dtype=np.float32)

    def view_matrices(self) -> dict[str, np.ndarray]:
        """Compute all four view matrices. Returns dict of name → (N, 4) array."""
        return {
            "struct":   self._struct_matrix(),
            "source":   self._source_matrix(),
            "temporal": self._temporal_matrix(),
            "arg":      self._arg_matrix(),
        }

    def to_particles(self) -> list[Particle]:
        """
        Interpret every TraceRecord as a Particle in execution phase space.

        Computes per-particle:
          position  — 16-dim blended embedding (all views, equal weight)
          velocity  — (position − parent.position) / max(lifetime, ε)
          mass      — depth + 1
          K         — ½ · mass · ||v||²
          U         — −log KDE(position projected to 2D)  [landscape energy]
          H         — K + U
        """
        from scipy.stats import gaussian_kde

        if not self.records:
            return []

        positions = self.to_matrix()          # (N, 16)
        idx_by_call = {r.call_index: i for i, r in enumerate(self.records)}

        # 2D projection for KDE potential energy
        coords_2d = self.project_pca(k=2)     # (N, 2)
        kde = gaussian_kde(coords_2d.T)
        density = kde(coords_2d.T)            # (N,)
        potential = -np.log(np.clip(density, density[density > 0].min() * 0.1, None))

        particles = []
        for i, rec in enumerate(self.records):
            mass = float(rec.depth + 1)

            parent_i = idx_by_call.get(rec.parent_call_index, -1)
            if parent_i >= 0:
                disp = positions[i] - positions[parent_i]
                tau = max(rec.duration_ms, 1e-6)
                velocity = disp / tau
            else:
                velocity = np.zeros(positions.shape[1], dtype=np.float32)

            K = 0.5 * mass * float(np.dot(velocity, velocity))
            U = float(potential[i])
            H = K + U

            particles.append(Particle(
                record=rec,
                position=positions[i],
                velocity=velocity,
                mass=mass,
                kinetic_energy=K,
                potential_energy=U,
                hamiltonian=H,
                parent_idx=parent_i,
            ))
        return particles

    def self_centroids(self, coords: Optional[np.ndarray] = None,
                       n_iter: int = 20) -> list[SelfCentroid]:
        """
        Compute self-consistent centroids — one per function, updated EM-style.

        Each centroid is initialized at the function's mean position, then
        iteratively refined by reassigning frames to their nearest centroid
        and recomputing center + temperature. Convergence is fast (frames
        already cluster by function, so this mainly sharpens the geometry).

        coords: optional (N, 2) projection; computed via PCA if not provided.
        """
        if not self.records:
            return []

        if coords is None:
            coords = self.project_pca(k=2)

        fn_names = sorted({r.fn_name for r in self.records})
        # initialize one centroid per function
        assignments = np.array([fn_names.index(r.fn_name) for r in self.records])

        for _ in range(n_iter):
            centers = np.array([
                coords[assignments == k].mean(axis=0) if (assignments == k).any()
                else np.zeros(2)
                for k in range(len(fn_names))
            ])
            # reassign each frame to nearest centroid
            dists = np.linalg.norm(
                coords[:, None, :] - centers[None, :, :], axis=2)  # (N, K)
            assignments = dists.argmin(axis=1)

        centroids = []
        for k, fn in enumerate(fn_names):
            mask = assignments == k
            if not mask.any():
                continue
            pts = coords[mask]
            center = pts.mean(axis=0)
            # temperature = mean squared distance from center (scalar variance)
            temperature = float(np.mean(np.sum((pts - center) ** 2, axis=1)))
            temperature = max(temperature, 1e-6)
            centroids.append(SelfCentroid(
                fn_name=fn,
                center=center,
                temperature=temperature,
                mass=float(mask.sum()),
            ))
        return centroids

    def mean_field_potential(self, coords: np.ndarray,
                             centroids: list[SelfCentroid]) -> np.ndarray:
        """
        Evaluate the superposed gravitational potential from all centroids
        at each point in coords (N, 2). Returns (N,) array.
        Lower = deeper well = more stable.
        """
        V = np.zeros(len(coords))
        for sc in centroids:
            d2 = np.sum((coords - sc.center) ** 2, axis=1)
            V -= sc.mass * np.exp(-d2 / (2.0 * sc.temperature))
        return V

    def to_matrix(self, weights: Optional[dict[str, float]] = None) -> np.ndarray:
        """
        Blend view matrices into a single (N, 16) matrix for projection.
        weights: dict of view_name → scalar weight (default: all 1.0).
        Views are L2-normalized before blending so no view dominates by scale.
        """
        if not self.records:
            return np.zeros((0, 16), dtype=np.float32)
        views = self.view_matrices()
        w = {v: weights.get(v, 1.0) if weights else 1.0 for v in views}
        parts = []
        for name, mat in views.items():
            norm = np.linalg.norm(mat, axis=0, keepdims=True)
            norm = np.where(norm > 0, norm, 1.0)
            parts.append((mat / norm) * w[name])
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ── Lyapunov spectrum ──────────────────────────────────────────────────────

    def lyapunov_spectrum(self) -> np.ndarray:
        """
        Estimate a local Lyapunov exponent λ for each frame.

        Strategy: sibling divergence.

        Every call spawns children from the same parent frame.  For frame i
        with parent p, its "siblings" are other frames whose parent is also p
        (e.g. fib(n-1) and fib(n-2) are siblings — two trajectories launched
        from the same state).

          d_birth   = ||x_i − x_p||          distance from parent at birth
          d_sibling = mean ||x_i − x_s||     mean distance to sibling frames
          λ_i       = log(d_sibling / (d_birth + ε))

        Interpretation:
          λ > 0  → trajectories diverge after leaving parent  (unstable, near
                   a separatrix — the "self boundary")
          λ < 0  → trajectories converge (stable, deep inside a basin)
          λ ≈ 0  → neutral / single child

        For root frames or only-children, falls back to k-NN neighborhood
        divergence within the same function.

        Returns ndarray shape (N,) aligned with self.records.
        """
        if len(self.records) < 4:
            return np.zeros(len(self.records))

        M = self.to_matrix()      # (N, D) — full multi-view feature matrix
        N = len(self.records)
        pi_arr = np.array([r.parent_call_index for r in self.records])

        # call_index → row index (parent lookup in O(1))
        ci_to_idx: dict[int, int] = {
            r.call_index: i for i, r in enumerate(self.records)
        }

        lambdas = np.zeros(N)

        for i, rec in enumerate(self.records):
            parent_ci = rec.parent_call_index

            # ── sibling divergence path ────────────────────────────────────
            if parent_ci >= 0 and parent_ci in ci_to_idx:
                p_idx = ci_to_idx[parent_ci]
                d_parent = float(np.linalg.norm(M[i] - M[p_idx])) + 1e-10

                sibling_mask = (pi_arr == parent_ci)
                sibling_mask[i] = False
                sibling_idxs = np.where(sibling_mask)[0]

                if len(sibling_idxs) > 0:
                    d_sib = (float(np.mean(
                        np.linalg.norm(M[sibling_idxs] - M[i], axis=1)))
                        + 1e-10)
                    lambdas[i] = math.log(d_sib / d_parent)
                    continue

            # ── k-NN fallback for roots and only-children ─────────────────
            fn_mask = np.array([r.fn_name == rec.fn_name
                                for r in self.records])
            fn_mask[i] = False
            fn_idxs = np.where(fn_mask)[0]
            if len(fn_idxs) < 2:
                lambdas[i] = 0.0
                continue
            dists = np.linalg.norm(M[fn_idxs] - M[i], axis=1)
            k = min(5, len(fn_idxs))
            near = np.sort(dists)[:k]
            far  = np.sort(dists)[-k:]
            lambdas[i] = math.log(
                (float(np.mean(far)) + 1e-10) /
                (float(np.mean(near)) + 1e-10)
            )

        return lambdas


    # ── phase synchronization (Kuramoto) ───────────────────────────────────────

    def phase_angles(self, coords: np.ndarray) -> np.ndarray:
        """
        Phase angle of each frame relative to its basin centroid.

          theta_i = atan2(y_i - cy_fn,  x_i - cx_fn)

        where (cx_fn, cy_fn) is the centroid of frame i's function.
        Returns ndarray shape (N,) in [-pi, pi].

        Frames deep in the basin cluster tightly in angle; frames near the
        separatrix scatter.  When multiple frames from different functions
        share the same angle, they are phase-aligned across basins.
        """
        centroids = self.self_centroids(coords=coords)
        centroid_map = {sc.fn_name: sc.center for sc in centroids}
        fallback = np.array([coords[:, 0].mean(), coords[:, 1].mean()])

        angles = np.empty(len(self.records))
        for i, rec in enumerate(self.records):
            cx, cy = centroid_map.get(rec.fn_name, fallback)
            angles[i] = math.atan2(float(coords[i, 1]) - float(cy),
                                   float(coords[i, 0]) - float(cx))
        return angles

    def order_parameter_series(self, window: int = 20) -> dict:
        """
        Kuramoto order parameter r(t) over the execution timeline.

        The Kuramoto order parameter measures phase coherence:
          r(t) * exp(i*psi(t)) = (1/N) * sum_j exp(i * theta_j)

          r = 1  ->  all phases aligned  (fully phase-locked)
          r = 0  ->  phases uniform      (incoherent)

        We compute three series, all indexed by call_index:

          r_global   -- cumulative over ALL frames seen so far
          r_per_fn   -- cumulative within each function separately
          r_window   -- sliding window of last `window` frames (local coherence)

        Sudden jumps in r_global mark phase-locking events: moments when the
        execution suddenly becomes geometrically coherent across basins.

        The mean phase psi(t) tracks which direction the coherent state is
        pointing -- when it stabilises, the system has locked.
        """
        coords = self.project_pca(k=2)
        angles = self.phase_angles(coords)

        # sort everything by call_index
        order = np.argsort([r.call_index for r in self.records])
        sorted_angles = angles[order]
        sorted_fns    = [self.records[i].fn_name for i in order]
        sorted_ci     = np.array([self.records[i].call_index for i in order])

        fn_names = sorted({r.fn_name for r in self.records})
        N = len(sorted_angles)

        # cumulative phasors
        cum_phasor = np.zeros(N, dtype=complex)
        fn_phasors = {fn: np.zeros(N, dtype=complex) for fn in fn_names}
        fn_counts  = {fn: 0 for fn in fn_names}

        r_global  = np.zeros(N)
        r_per_fn  = {fn: np.zeros(N) for fn in fn_names}
        psi_global = np.zeros(N)

        running_sum = 0 + 0j
        fn_running  = {fn: 0 + 0j for fn in fn_names}

        for t, (theta, fn) in enumerate(zip(sorted_angles, sorted_fns)):
            phasor = complex(math.cos(theta), math.sin(theta))
            running_sum += phasor
            fn_running[fn] += phasor
            fn_counts[fn]  += 1

            r_global[t]   = abs(running_sum) / (t + 1)
            psi_global[t] = math.atan2(running_sum.imag, running_sum.real)

            for fn2 in fn_names:
                c = fn_counts[fn2]
                r_per_fn[fn2][t] = (abs(fn_running[fn2]) / c) if c > 0 else 0.0

        # sliding-window order parameter (local coherence)
        r_window = np.zeros(N)
        for t in range(N):
            lo = max(0, t - window + 1)
            local_phasors = [complex(math.cos(a), math.sin(a))
                             for a in sorted_angles[lo:t + 1]]
            r_window[t] = abs(sum(local_phasors)) / len(local_phasors)

        return {
            "call_indices": sorted_ci,
            "r_global":     r_global,
            "r_per_fn":     r_per_fn,
            "r_window":     r_window,
            "psi_global":   psi_global,
            "fn_names":     fn_names,
            "angles":       sorted_angles,
        }

    def plot_phase_sync(
        self,
        path: str = "trace_phase_sync.png",
        window: int = 20,
        title: str = "Kuramoto Phase Synchronization of Execution Basins",
    ) -> None:
        """
        Two-panel phase-synchronization portrait.

        Left panel — Phase geometry (2D scatter, colour = theta):
          Each frame coloured by its phase angle theta relative to its
          basin centroid.  Frames in the same colour are phase-aligned.
          A ring of uniform colour = well-ordered basin.
          Mixed colours near the separatrix = incoherent boundary.

        Right panel — Order parameter r(t) vs call_index:
          r_global  (white)  -- overall synchrony, all functions
          r_window  (gold)   -- local coherence in last `window` frames
          r_per_fn  (colour) -- per-function coherence

          r -> 1: phase-locked  (execution has settled into a coherent state)
          r -> 0: disordered    (mixed phases, near a transition)

          Sudden jumps in r_global or r_window are phase-locking events --
          the computational equivalent of the "lightning bolt" insight:
          distributed execution suddenly moving as one.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib

        series = self.order_parameter_series(window=window)
        coords = self.project_pca(k=2)
        angles = self.phase_angles(coords)

        x, y = coords[:, 0], coords[:, 1]
        fn_names = series["fn_names"]
        n_fns = len(fn_names)
        cmap_fn = matplotlib.colormaps.get_cmap("tab10").resampled(n_fns)
        fn_color = {fn: cmap_fn(i / max(n_fns - 1, 1))
                    for i, fn in enumerate(fn_names)}

        fig, (ax_geo, ax_r) = plt.subplots(
            1, 2, figsize=(16, 7),
            gridspec_kw={"width_ratios": [1.1, 1.6]})

        # ── Left: phase geometry ──────────────────────────────────────────────
        cmap_phase = matplotlib.colormaps["hsv"]
        # normalise angles from [-pi, pi] to [0, 1] for the colormap
        phase_norm = (angles + math.pi) / (2 * math.pi)
        sc = ax_geo.scatter(x, y, c=phase_norm, cmap=cmap_phase,
                            s=22, alpha=0.85, linewidths=0,
                            vmin=0, vmax=1, zorder=3)
        plt.colorbar(sc, ax=ax_geo,
                     label="Phase angle theta  (hue = direction from centroid)",
                     fraction=0.046)
        # centroid markers + basin labels
        centroids = self.self_centroids(coords=coords)
        for sc_c in centroids:
            ax_geo.plot(*sc_c.center, "w^", markersize=10, zorder=5,
                        markeredgecolor="k", markeredgewidth=0.7)
            yr = float(y.max() - y.min()) or 1.0
            ax_geo.text(sc_c.center[0], sc_c.center[1] + yr * 0.04,
                        sc_c.fn_name, fontsize=7, ha="center", color="white",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black",
                                  alpha=0.6, lw=0), zorder=6)
        ax_geo.set_xlabel("PC 1")
        ax_geo.set_ylabel("PC 2")
        ax_geo.set_title("Phase geometry  (colour = theta)")

        # ── Right: order parameter r(t) ───────────────────────────────────────
        ci = series["call_indices"]

        # per-function r
        for fn in fn_names:
            ax_r.plot(ci, series["r_per_fn"][fn],
                      color=fn_color[fn], lw=1.4, alpha=0.7,
                      linestyle="--", label=f"r  {fn}")

        # sliding window (local coherence)
        ax_r.plot(ci, series["r_window"], color="gold",
                  lw=1.8, alpha=0.85, label=f"r_window  (w={window})")

        # global cumulative
        ax_r.plot(ci, series["r_global"], color="white",
                  lw=2.5, label="r_global  (cumulative)")

        # detect phase-locking events: r_window jumps > 0.15 in one step
        r_w = series["r_window"]
        jumps = np.where(np.diff(r_w) > 0.15)[0]
        for j in jumps:
            ax_r.axvline(ci[j + 1], color="cyan", lw=1.0,
                         alpha=0.6, linestyle=":")
            ax_r.text(ci[j + 1], float(r_w[j + 1]) + 0.02,
                      f"lock\nt={ci[j+1]}",
                      fontsize=6, color="cyan", ha="center")

        ax_r.set_ylim(0, 1.05)
        ax_r.set_xlabel("Call index (execution time)")
        ax_r.set_ylabel("Order parameter  r  (0=disordered, 1=phase-locked)")
        ax_r.set_title("Kuramoto r(t)  —  phase-locking over execution timeline")
        ax_r.legend(fontsize=8, loc="lower right")
        ax_r.axhline(0.9, color="white", lw=0.6, alpha=0.3, linestyle="--")
        ax_r.text(ci[0], 0.91, "r=0.9  (near-locked)", fontsize=6,
                  color="white", alpha=0.5)

        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        r_final = float(series["r_global"][-1])
        r_peak  = float(series["r_window"].max())
        lock_t  = int(ci[jumps[0] + 1]) if len(jumps) > 0 else -1
        print(f"Saved: {path}  "
              f"(r_final={r_final:.3f}, r_peak_window={r_peak:.3f}, "
              f"phase-lock events={len(jumps)}"
              + (f", first lock t={lock_t}" if lock_t >= 0 else "") + ")")


    def criticality_index(self, window: int = 20) -> dict:
        """
        Joint lightning-bolt detector.

        The "lightning bolt" is the joint event where three signals cross a
        critical threshold simultaneously:

          1. Latent charge  rho(t)  -- KDE density at each frame's position.
                                       High density = the system has visited
                                       this region often; charge is accumulated.

          2. Causal weight  A(t)    -- normalised causal attribution of the
                                       frame.  High A = this frame's state
                                       propagates far downstream; it is a
                                       leverage point in the shadow manifold.

          3. Phase coherence  r(t)  -- Kuramoto sliding-window order parameter.
                                       High r = nearby frames are phase-locked;
                                       distributed execution is moving as one.

        Joint criticality index (geometric mean of the three):

          C(t) = ( rho_norm(t) * A_norm(t) * r_window(t) ) ^ (1/3)

        C -> 1 : all three signals peak together  ->  lightning bolt
        C -> 0 : signals are decoupled            ->  ordinary execution

        Returns dict with keys:
          call_indices, C, rho_norm, A_norm, r_window, peak_idx, peak_t
        """
        from scipy.stats import gaussian_kde

        coords  = self.project_pca(k=2)
        x, y    = coords[:, 0], coords[:, 1]

        # ── 1. latent charge rho(t) ───────────────────────────────────────────
        kde         = gaussian_kde(np.vstack([x, y]))
        log_density = kde(np.vstack([x, y]))          # shape (N,)
        rho         = np.clip(log_density, 1e-12, None)
        rho_norm    = rho / rho.max()

        # ── 2. causal attribution A(t) ────────────────────────────────────────
        attribution = self.causal_attribution()
        A_max       = attribution.max()
        A_norm      = attribution / (A_max if A_max > 0 else 1.0)

        # ── 3. Kuramoto r_window(t) ───────────────────────────────────────────
        series   = self.order_parameter_series(window=window)
        r_window = series["r_window"]

        # sort everything by call_index so the series align
        order     = np.argsort([r.call_index for r in self.records])
        ci_sorted = np.array([self.records[i].call_index for i in order])
        rho_s     = rho_norm[order]
        A_s       = A_norm[order]
        # r_window is already sorted by call_index via order_parameter_series

        # joint criticality — geometric mean
        C = (rho_s * A_s * r_window) ** (1.0 / 3.0)

        peak_idx = int(np.argmax(C))
        peak_t   = int(ci_sorted[peak_idx])

        return {
            "call_indices": ci_sorted,
            "C":            C,
            "rho_norm":     rho_s,
            "A_norm":       A_s,
            "r_window":     r_window,
            "peak_idx":     peak_idx,
            "peak_t":       peak_t,
            "fn_at_peak":   self.records[order[peak_idx]].fn_name,
        }

    def plot_criticality(
        self,
        path: str = "trace_criticality.png",
        window: int = 20,
        title: str = "Joint Criticality Index — The Lightning-Bolt Detector",
    ) -> None:
        """
        Plot the joint criticality index C(t) and its three components.

        Four stacked panels (shared x = call_index):
          1. C(t)       joint criticality  (filled, white glow at peak)
          2. rho(t)     latent charge      (KDE density at frame position)
          3. A(t)       causal attribution (backward credit)
          4. r(t)       phase coherence    (Kuramoto window)

        The peak of C marks the frame where all three forces align: the
        execution landscape has charged, credit has propagated, and phases
        have locked.  That is the lightning bolt.

        A function-identity strip runs along the bottom, colouring each
        call_index by which function was executing -- so you can see which
        algorithm was running at the moment of peak criticality.
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import matplotlib

        data    = self.criticality_index(window=window)
        ci      = data["call_indices"]
        fn_names = sorted({r.fn_name for r in self.records})
        n_fns    = len(fn_names)
        fn_idx   = {fn: i for i, fn in enumerate(fn_names)}
        cmap_fn  = matplotlib.colormaps.get_cmap("tab10").resampled(n_fns)
        fn_color = {fn: cmap_fn(i / max(n_fns - 1, 1))
                    for i, fn in enumerate(fn_names)}

        # sort records by call_index for the identity strip
        order    = np.argsort([r.call_index for r in self.records])
        fn_strip = np.array([fn_idx[self.records[i].fn_name]
                             for i in order], dtype=float)

        fig = plt.figure(figsize=(14, 10))
        gs  = gridspec.GridSpec(
            5, 1, height_ratios=[3, 1.5, 1.5, 1.5, 0.25],
            hspace=0.08)

        ax_C   = fig.add_subplot(gs[0])
        ax_rho = fig.add_subplot(gs[1], sharex=ax_C)
        ax_A   = fig.add_subplot(gs[2], sharex=ax_C)
        ax_r   = fig.add_subplot(gs[3], sharex=ax_C)
        ax_fn  = fig.add_subplot(gs[4], sharex=ax_C)

        peak_t = data["peak_t"]

        # ── C(t) ─────────────────────────────────────────────────────────────
        ax_C.fill_between(ci, data["C"], alpha=0.35, color="white")
        ax_C.plot(ci, data["C"], color="white", lw=2.0)
        ax_C.axvline(peak_t, color="cyan", lw=1.5, linestyle="--", alpha=0.9)
        ax_C.scatter([peak_t], [data["C"][data["peak_idx"]]],
                     s=140, color="cyan", zorder=5,
                     edgecolors="k", linewidths=0.8)
        peak_label = f"  PEAK  t={peak_t}  fn={data['fn_at_peak']}"
        ax_C.text(peak_t, float(data["C"][data["peak_idx"]]) + 0.02,
                  peak_label,
                  fontsize=8, color="cyan", va="bottom")
        ax_C.set_ylabel("C(t)")
        ax_C.set_ylim(0, 1.05)
        ax_C.set_title(title)

        # ── rho(t) ───────────────────────────────────────────────────────────
        ax_rho.fill_between(ci, data["rho_norm"], alpha=0.4, color="orange")
        ax_rho.plot(ci, data["rho_norm"], color="orange", lw=1.4)
        ax_rho.axvline(peak_t, color="cyan", lw=0.8, linestyle="--", alpha=0.6)
        ax_rho.set_ylabel("rho  (charge)")
        ax_rho.set_ylim(0, 1.05)

        # ── A(t) ─────────────────────────────────────────────────────────────
        ax_A.fill_between(ci, data["A_norm"], alpha=0.4, color="magenta")
        ax_A.plot(ci, data["A_norm"], color="magenta", lw=1.4)
        ax_A.axvline(peak_t, color="cyan", lw=0.8, linestyle="--", alpha=0.6)
        ax_A.set_ylabel("A  (attribution)")
        ax_A.set_ylim(0, 1.05)

        # ── r_window(t) ───────────────────────────────────────────────────────
        ax_r.fill_between(ci, data["r_window"], alpha=0.4, color="gold")
        ax_r.plot(ci, data["r_window"], color="gold", lw=1.4)
        ax_r.axvline(peak_t, color="cyan", lw=0.8, linestyle="--", alpha=0.6)
        ax_r.set_ylabel("r  (coherence)")
        ax_r.set_ylim(0, 1.05)
        ax_r.set_xlabel("Call index (execution time)")

        # ── function identity strip ───────────────────────────────────────────
        ax_fn.imshow(fn_strip[np.newaxis, :],
                     aspect="auto", cmap="tab10",
                     vmin=-0.5, vmax=n_fns - 0.5,
                     extent=[ci[0], ci[-1], 0, 1])
        ax_fn.set_yticks([])
        ax_fn.set_xlabel("")
        # legend patches
        import matplotlib.patches as mpatches
        patches = [mpatches.Patch(color=fn_color[fn], label=fn)
                   for fn in fn_names]
        ax_fn.legend(handles=patches, loc="upper right",
                     fontsize=7, ncol=n_fns,
                     bbox_to_anchor=(1.0, 2.5))

        for ax in [ax_C, ax_rho, ax_A, ax_r]:
            ax.tick_params(labelbottom=False)

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        print(f"Saved: {path}  "
              f"(peak C={data['C'][data['peak_idx']]:.3f} "
              f"at t={peak_t}, fn={data['fn_at_peak']})")



    # ── p-adic metric (carry / Galois structure) ──────────────────────────────

    def padic_distance_matrix(self, p: int = 2) -> "np.ndarray":
        """
        Compute the p-adic distance matrix over the call tree.

        For two frames i, j:
          LCA(i,j) = their lowest common ancestor in the call tree
          d_p(i,j) = p^{-depth(LCA(i,j))}

        This is the arithmetic carry distance: two frames are p-adically
        CLOSE when their lowest common ancestor is DEEP (same sub-tree),
        and FAR when they diverge high up in the tree (different algorithms).

        By Kummer's theorem, the LCA depth equals the number of carries
        when adding the two branch-lengths in base p — so this metric
        literally counts carry events, which are the bifurcation points.

        Returns:
          D  — (N, N) symmetric distance matrix, values in (0, 1]
        """
        N = len(self.records)
        if N == 0:
            return np.zeros((0, 0))

        # build ancestor chain: frame_idx → [call_index, parent_ci, ...]
        ci_to_idx: dict = {r.call_index: i for i, r in enumerate(self.records)}
        ancestors: list = []
        for rec in self.records:
            chain = []
            ci = rec.call_index
            while ci >= 0:
                chain.append(ci)
                if ci in ci_to_idx:
                    ci = self.records[ci_to_idx[ci]].parent_call_index
                else:
                    break
            ancestors.append(chain)

        # ancestor sets for fast LCA lookup
        anc_sets = [set(chain) for chain in ancestors]

        D = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            for j in range(i + 1, N):
                # walk j's chain until we hit a common ancestor with i
                lca_depth = 0
                for ci in ancestors[j]:
                    if ci in anc_sets[i]:
                        if ci in ci_to_idx:
                            lca_depth = self.records[ci_to_idx[ci]].depth
                        break
                # p^{-lca_depth - 1}: +1 so root (depth=0) → 0.5, not 1.0
                d = float(p) ** (-(lca_depth + 1))
                D[i, j] = D[j, i] = d

        return D

    def project_padic(self, p: int = 2) -> "np.ndarray":
        """
        Embed the p-adic distance matrix into 2D via MDS.
        Returns (N, 2) array of coordinates in the p-adic representation.
        """
        from sklearn.manifold import MDS
        D = self.padic_distance_matrix(p=p)
        if D.shape[0] < 3:
            return np.zeros((D.shape[0], 2))
        mds = MDS(n_components=2, dissimilarity="precomputed",
                  random_state=42, normalized_stress=False)
        return mds.fit_transform(D)

    def plot_padic(
        self,
        path: str = "trace_padic.png",
        p: int = 2,
        title: str = "p-adic vs Euclidean Metric — Galois Symmetry Structure",
    ) -> None:
        """
        Three-panel plot revealing the Galois-like symmetry structure.

        Left   — PCA embedding (Euclidean metric in feature space)
        Centre — p-adic MDS embedding (carry / LCA tree metric)
        Right  — Representation divergence map:
                   colour = ||pos_padic - pos_pca|| after Procrustes alignment
                   This is the "Galois discrepancy": where the two coordinate
                   systems disagree marks the separatrix / bifurcation surface.

        The hypothesis: divergence should correlate with Lyapunov λ > 0
        (near separatrix) and with high criticality C(t) (near lightning bolt).
        Both are detected here by pure arithmetic — no KDE, no Sobel gradients.
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from scipy.spatial import procrustes

        if len(self.records) < 4:
            print("Not enough records for p-adic plot.")
            return

        coords_pca   = self.project_pca(k=2)
        coords_padic = self.project_padic(p=p)

        # Procrustes alignment: rotate/scale p-adic coords to match PCA
        _, coords_padic_aligned, disparity = procrustes(coords_pca, coords_padic)

        # per-frame divergence (Euclidean distance between aligned positions)
        divergence = np.linalg.norm(coords_pca - coords_padic_aligned, axis=1)
        div_norm   = (divergence - divergence.min()) / (divergence.max() - divergence.min() + 1e-12)

        # per-frame Lyapunov for edge colouring
        lam = self.lyapunov_spectrum()

        fn_names   = [r.fn_name for r in self.records]
        unique_fns = sorted(set(fn_names))
        palette    = plt.cm.tab10(np.linspace(0, 1, max(len(unique_fns), 2)))
        fn_colour  = {fn: palette[i] for i, fn in enumerate(unique_fns)}
        colours    = [fn_colour[fn] for fn in fn_names]

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.patch.set_facecolor("#0d0d0d")
        for ax in axes:
            ax.set_facecolor("#111111")
            for sp in ax.spines.values():
                sp.set_color("#333333")
            ax.tick_params(colors="#888888")
            ax.xaxis.label.set_color("#aaaaaa")
            ax.yaxis.label.set_color("#aaaaaa")
            ax.title.set_color("#dddddd")

        # ── left: PCA ─────────────────────────────────────────────────────────
        ax = axes[0]
        for fn in unique_fns:
            mask = [i for i, f in enumerate(fn_names) if f == fn]
            ax.scatter(coords_pca[mask, 0], coords_pca[mask, 1],
                       c=[colours[i] for i in mask], s=22, alpha=0.8,
                       label=fn, zorder=3)
        ax.set_title("PCA  (Euclidean / feature space)")
        ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="#cccccc",
                  facecolor="#1a1a1a")

        # ── centre: p-adic MDS ────────────────────────────────────────────────
        ax = axes[1]
        for fn in unique_fns:
            mask = [i for i, f in enumerate(fn_names) if f == fn]
            ax.scatter(coords_padic_aligned[mask, 0],
                       coords_padic_aligned[mask, 1],
                       c=[colours[i] for i in mask], s=22, alpha=0.8,
                       label=fn, zorder=3)
        ax.set_title(f"{p}-adic MDS  (carry / LCA tree metric)")
        ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="#cccccc",
                  facecolor="#1a1a1a")

        # ── right: divergence (Galois discrepancy) ────────────────────────────
        ax = axes[2]
        # background scatter sized by divergence, coloured by divergence
        sc = ax.scatter(
            coords_pca[:, 0], coords_pca[:, 1],
            c=div_norm, cmap="inferno",
            s=20 + 150 * div_norm, alpha=0.9,
            edgecolors=["#ff2020" if l > 0 else "#202020" for l in lam],
            linewidths=0.6, zorder=3,
        )
        # draw lines connecting same frame in both embeddings (residual arrows)
        for i in range(len(coords_pca)):
            if div_norm[i] > 0.5:   # only show high-divergence arrows
                ax.annotate(
                    "", xy=(coords_padic_aligned[i, 0], coords_padic_aligned[i, 1]),
                    xytext=(coords_pca[i, 0], coords_pca[i, 1]),
                    arrowprops=dict(arrowstyle="->",
                                   color=cm.inferno(div_norm[i]),
                                   alpha=0.6, lw=0.8),
                )
        plt.colorbar(sc, ax=ax, label="representation divergence", shrink=0.8)
        ax.set_title("Galois Discrepancy  (PCA ↔ p-adic disagreement)")
        ax.set_xlabel("PC 1  (PCA base)"); ax.set_ylabel("PC 2  (PCA base)")

        # Procrustes disparity as subtitle
        fig.suptitle(
            title + f"   |   Procrustes disparity = {disparity:.4f}   |   p = {p}",
            color="#eeeeee", fontsize=10, y=1.01,
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        # report top divergence frames
        top5 = np.argsort(divergence)[::-1][:5]
        print(f"Saved: {path}  (Procrustes disparity={disparity:.4f})")
        print("  Top-5 divergence frames (arithmetic ↔ geometric disagreement):")
        for k in top5:
            rec = self.records[k]
            print(f"    {rec.fn_name:<14} depth={rec.depth:<3} "
                  f"ci={rec.call_index:<4} "
                  f"div={divergence[k]:.4f}  lam={lam[k]:+.3f}")


    def padic_divergence(self, p: int = 2) -> "np.ndarray":
        """
        Per-frame representation divergence: how much the p-adic (arithmetic)
        metric and the Euclidean (feature) metric disagree about this frame's
        neighbourhood.

        Steps:
          1. PCA 2D coords  (Euclidean / feature space)
          2. p-adic MDS 2D coords  (carry / LCA tree metric)
          3. Procrustes-align the two embeddings
          4. Return ||pos_pca[i] - pos_padic_aligned[i]|| per frame

        High divergence = the two representations disagree = near separatrix.
        """
        from scipy.spatial import procrustes
        coords_pca   = self.project_pca(k=2)
        coords_padic = self.project_padic(p=p)
        _, coords_aligned, _ = procrustes(coords_pca, coords_padic)
        return np.linalg.norm(coords_pca - coords_aligned, axis=1)

    def plot_representation_correlation(
        self,
        path: str = "trace_repr_corr.png",
        p: int = 2,
        title: str = "Representation Correlation — Arithmetic vs Dynamical Detectors",
    ) -> None:
        """
        Tests the Galois hypothesis: are the p-adic carry detector, the
        joint criticality index C(t), and the Lyapunov spectrum λ all
        measuring the same separatrix events?

        Four-panel plot:
          Top-left    — divergence vs C(t)   scatter
          Top-right   — divergence vs λ      scatter
          Bottom-left — C(t) vs λ            scatter
          Bottom-right— signal traces over call index (all three normalised)

        Pearson r and Spearman ρ printed for each pair.

        The hypothesis predicts:
          divergence ↔ C(t)  strongly correlated  → carry ≡ criticality
          divergence ↔ λ     moderately correlated → carry detects instability
          C(t) ↔ λ           moderate              → criticality ≠ just instability
        """
        import matplotlib.pyplot as plt
        from scipy.stats import pearsonr, spearmanr

        if len(self.records) < 4:
            return

        # ── compute the three signals ─────────────────────────────────────────
        divergence = self.padic_divergence(p=p)   # per frame, unordered
        lambdas    = self.lyapunov_spectrum()      # per frame, unordered
        crit       = self.criticality_index()      # sorted by call_index

        # criticality is indexed by call_index; align to self.records order
        ci_to_C = {int(ci): float(c)
                   for ci, c in zip(crit["call_indices"], crit["C"])}
        C = np.array([ci_to_C.get(r.call_index, 0.0) for r in self.records])

        # normalise all to [0,1] for fair comparison
        def norm(v):
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo + 1e-12)

        D = norm(divergence)
        L = norm(lambdas)      # raw λ can be negative; norm lifts to [0,1]
        Cn = norm(C)

        fn_names   = [r.fn_name for r in self.records]
        unique_fns = sorted(set(fn_names))
        palette    = plt.cm.tab10(np.linspace(0, 1, max(len(unique_fns), 2)))
        fn_colour  = {fn: palette[i] for i, fn in enumerate(unique_fns)}
        colours    = np.array([fn_colour[fn] for fn in fn_names])

        call_indices = np.array([r.call_index for r in self.records])
        order        = np.argsort(call_indices)

        # ── correlations ──────────────────────────────────────────────────────
        pairs = [
            ("divergence", "C(t)",    D,  Cn),
            ("divergence", "lambda",  D,  L),
            ("C(t)",       "lambda",  Cn, L),
        ]
        corr_results = {}
        for name_a, name_b, a, b in pairs:
            pr, pp = pearsonr(a, b)
            sr, sp = spearmanr(a, b)
            corr_results[(name_a, name_b)] = (pr, pp, sr, sp)

        # ── plot ──────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.patch.set_facecolor("#0d0d0d")
        for ax in axes.flat:
            ax.set_facecolor("#111111")
            for sp in ax.spines.values():
                sp.set_color("#333333")
            ax.tick_params(colors="#888888")
            ax.xaxis.label.set_color("#aaaaaa")
            ax.yaxis.label.set_color("#aaaaaa")
            ax.title.set_color("#dddddd")

        scatter_pairs = [
            (axes[0, 0], D,  Cn, "divergence (p-adic)", "criticality C(t)", "divergence", "C(t)"),
            (axes[0, 1], D,  L,  "divergence (p-adic)", "Lyapunov λ (norm)", "divergence", "lambda"),
            (axes[1, 0], Cn, L,  "criticality C(t)",    "Lyapunov λ (norm)", "C(t)",       "lambda"),
        ]

        for ax, x, y, xlabel, ylabel, ka, kb in scatter_pairs:
            ax.scatter(x, y, c=colours, s=18, alpha=0.75, zorder=3)
            # least-squares fit line
            m, b_fit = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 100)
            ax.plot(xs, m * xs + b_fit, color="#ff8844", lw=1.2,
                    alpha=0.8, zorder=4)
            pr, pp, sr, sp = corr_results[(ka, kb)]
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            sig_p = "***" if pp < 0.001 else "**" if pp < 0.01 else "*" if pp < 0.05 else ""
            sig_s = "***" if sp < 0.001 else "**" if sp < 0.01 else "*" if sp < 0.05 else ""
            ax.set_title(
                f"Pearson r={pr:+.3f}{sig_p}   Spearman rho={sr:+.3f}{sig_s}",
                fontsize=9,
            )
            # legend
            for fn in unique_fns:
                ax.scatter([], [], c=[fn_colour[fn]], s=30,
                           label=fn, alpha=0.9)
            ax.legend(fontsize=7, framealpha=0.3, labelcolor="#cccccc",
                      facecolor="#1a1a1a")

        # ── bottom-right: signal traces over time ─────────────────────────────
        ax = axes[1, 1]
        t = call_indices[order]
        ax.plot(t, D[order],  color="#44aaff", lw=1.2, alpha=0.85,
                label="divergence (p-adic)")
        ax.plot(t, Cn[order], color="#ffaa22", lw=1.2, alpha=0.85,
                label="criticality C(t)")
        ax.plot(t, L[order],  color="#88ff66", lw=1.0, alpha=0.7,
                label="Lyapunov λ (norm)")
        ax.set_xlabel("call index (time)")
        ax.set_ylabel("normalised value")
        ax.set_title("Signal traces over execution time")
        ax.legend(fontsize=8, framealpha=0.3, labelcolor="#cccccc",
                  facecolor="#1a1a1a")

        fig.suptitle(title, color="#eeeeee", fontsize=11, y=1.01)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {path}")
        print("  Representation correlations:")
        for (ka, kb), (pr, pp, sr, sp) in corr_results.items():
            sig = "***" if min(pp, sp) < 0.001 else "**" if min(pp, sp) < 0.01 else "*" if min(pp, sp) < 0.05 else "(n.s.)"
            print(f"    {ka:<12} vs {kb:<10}  "
                  f"Pearson r={pr:+.3f}  Spearman rho={sr:+.3f}  {sig}")

    # ── conjugate shadow manifold ─────────────────────────────────────────────

    def annotate_conjugate(self, temperature: float = 1.0) -> None:
        """
        Backfill physics into every ConjugateFrame in self.shadow.

        After this call, each shadow frame carries:
          free_energy  — F = U − T·S at this frame's 2D PCA position
          lyapunov     — local divergence rate λ
          attribution  — causal leverage (backprop through call tree)
          phase        — Kuramoto phase angle θ relative to basin centroid
          criticality  — joint C(t) at this frame's call-index position

        The shadow manifold is then live: query, sort, filter, or visualise.
        """
        if not self.records:
            return

        from scipy.stats import gaussian_kde

        N = len(self.records)
        coords = self.project_pca(k=2)

        # ── free energy ───────────────────────────────────────────────────────
        kde = gaussian_kde(coords.T)
        density = kde(coords.T)
        density = np.clip(density, 1e-12, None)
        U = -np.log(density)
        # approximate entropy S via per-function centroid dispersion
        fn_names = [r.fn_name for r in self.records]
        unique_fns = list(set(fn_names))
        S = np.zeros(N)
        for fn in unique_fns:
            mask = np.array([n == fn for n in fn_names])
            pts = coords[mask]
            if len(pts) > 1:
                disp = float(np.mean(np.std(pts, axis=0)))
            else:
                disp = 0.0
            S[mask] = disp
        F = U - temperature * S

        # ── lyapunov ──────────────────────────────────────────────────────────
        lambdas = self.lyapunov_spectrum()

        # ── attribution ───────────────────────────────────────────────────────
        attribution = self.causal_attribution()

        # ── phase angles ──────────────────────────────────────────────────────
        phases = self.phase_angles(coords)

        # ── criticality series (aligned by call_index) ────────────────────────
        crit = self.criticality_index()
        ci_to_C = {int(ci): float(c) for ci, c in zip(crit["call_indices"], crit["C"])}

        # ── backfill ─────────────────────────────────────────────────────────
        for i, (rec, cf) in enumerate(zip(self.records, self.shadow)):
            if cf is None:
                continue
            cf.free_energy = float(F[i])
            cf.lyapunov    = float(lambdas[i])
            cf.attribution = float(attribution[i])
            cf.phase       = float(phases[i])
            cf.criticality = ci_to_C.get(rec.call_index, float("nan"))

    def describe_conjugate(self, top_n: int = 20) -> None:
        """
        Print a sorted table of the shadow manifold.
        Rows sorted by attribution descending — highest causal leverage first.
        Only frames whose ConjugateFrame was annotated are shown.
        """
        annotated = [
            (rec, cf) for rec, cf in zip(self.records, self.shadow)
            if cf is not None and not cf.overflowed and not (cf.attribution != cf.attribution)
        ]
        if not annotated:
            print("Shadow manifold not yet annotated — call annotate_conjugate() first.")
            return

        annotated.sort(key=lambda rc: rc[1].attribution, reverse=True)
        top = annotated[:top_n]

        hdr = f"{'#':>3}  {'fn':<14}  {'depth':>5}  {'F':>7}  {'lam':>7}  {'A':>7}  {'th/pi':>6}  {'C':>6}"
        print("\n-- Shadow Manifold  (top {} by attribution) --".format(top_n))
        print(hdr)
        print("─" * len(hdr))
        for rank, (rec, cf) in enumerate(top, 1):
            theta_pi = cf.phase / 3.14159
            row = (f"{rank:>3}  {rec.fn_name:<14}  {rec.depth:>5}  "
                   f"{cf.free_energy:>7.3f}  {cf.lyapunov:>7.3f}  "
                   f"{cf.attribution:>7.3f}  {theta_pi:>6.3f}  {cf.criticality:>6.3f}")
            print(row)

    def plot_conjugate(self, path: str = "trace_conjugate.png",
                       title: str = "Shadow Manifold — Annotated Conjugate Frames") -> None:
        """
        Visualise the conjugate shadow manifold.

        Left panel  — 2D PCA phase space:
          • point colour  = attribution  (plasma, low→dark, high→yellow)
          • point size    = criticality  (larger = near lightning bolt)
          • arrows        = phase direction (unit vector from basin centroid)

        Right panel — bar chart:
          top-15 frames by attribution, coloured by free energy.
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        annotated = [
            (i, rec, cf)
            for i, (rec, cf) in enumerate(zip(self.records, self.shadow))
            if cf is not None and not cf.overflowed and not (cf.attribution != cf.attribution)
        ]
        if not annotated:
            print("Shadow manifold not yet annotated — call annotate_conjugate() first.")
            return

        coords = self.project_pca(k=2)
        idxs   = [t[0] for t in annotated]
        recs   = [t[1] for t in annotated]
        cfs    = [t[2] for t in annotated]
        xy     = coords[idxs]

        A   = np.array([cf.attribution  for cf in cfs])
        C   = np.array([cf.criticality  for cf in cfs])
        F   = np.array([cf.free_energy  for cf in cfs])
        lam = np.array([cf.lyapunov     for cf in cfs])
        phi = np.array([cf.phase        for cf in cfs])

        A_norm = (A - A.min()) / (A.max() - A.min() + 1e-12)
        C_norm = (C - np.nanmin(C)) / (np.nanmax(C) - np.nanmin(C) + 1e-12)
        sizes  = 20 + 200 * C_norm

        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6))
        fig.patch.set_facecolor("#0d0d0d")
        for ax in (ax_left, ax_right):
            ax.set_facecolor("#111111")
            for sp in ax.spines.values():
                sp.set_color("#333333")
            ax.tick_params(colors="#aaaaaa")
            ax.xaxis.label.set_color("#aaaaaa")
            ax.yaxis.label.set_color("#aaaaaa")
            ax.title.set_color("#dddddd")

        # ── left: phase space scatter ──────────────────────────────────────────
        sc = ax_left.scatter(
            xy[:, 0], xy[:, 1],
            c=A_norm, cmap="plasma",
            s=sizes, alpha=0.85,
            edgecolors=["#ff4040" if l > 0 else "#404040" for l in lam],
            linewidths=0.6, zorder=3,
        )
        # phase direction arrows (unit vectors, faint)
        dx = np.cos(phi) * 0.06
        dy = np.sin(phi) * 0.06
        ax_left.quiver(
            xy[:, 0], xy[:, 1], dx, dy,
            color="#445566", alpha=0.5,
            width=0.002, headwidth=4, zorder=2,
        )
        # annotate top-5 attribution frames
        order_A = np.argsort(A)[::-1]
        for rank, k in enumerate(order_A[:5]):
            ax_left.annotate(
                f"{recs[k].fn_name}@{recs[k].depth}",
                xy=(xy[k, 0], xy[k, 1]),
                xytext=(8, 8), textcoords="offset points",
                fontsize=7, color="#ffdd88",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.7),
            )
        plt.colorbar(sc, ax=ax_left, label="attribution (normalised)", shrink=0.8)
        ax_left.set_xlabel("PC 1")
        ax_left.set_ylabel("PC 2")
        ax_left.set_title("Shadow Manifold — Phase Space")

        # ── right: top-15 by attribution ──────────────────────────────────────
        top15_idx = np.argsort(A)[::-1][:15]
        labels = [f"{recs[k].fn_name}@{recs[k].depth}  ci={recs[k].call_index}" for k in top15_idx]
        vals   = A[top15_idx]
        F_top  = F[top15_idx]
        # colour bars by free energy (viridis_r: high F = low viridis = purple)
        F_norm = (F_top - np.nanmin(F_top)) / (np.nanmax(F_top) - np.nanmin(F_top) + 1e-12)
        bar_colors = cm.viridis_r(F_norm)
        bars = ax_right.barh(range(len(vals)), vals[::-1], color=bar_colors[::-1], height=0.7)
        ax_right.set_yticks(range(len(vals)))
        ax_right.set_yticklabels(labels[::-1], fontsize=7, color="#aaaaaa")
        ax_right.set_xlabel("attribution")
        ax_right.set_title("Top-15 Shadow Frames  (bar colour = free energy F)")
        ax_right.invert_yaxis()

        fig.suptitle(title, color="#eeeeee", fontsize=11, y=1.01)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    # ── causal attribution ─────────────────────────────────────────────────────

    def causal_attribution(self, signal=None, temperature: float = 1.0):
        """
        Backpropagation through the call tree.

        Analog to neural network backprop:
          forward pass  -> execution trace (already captured)
          loss signal   -> seed value per frame (default: Hamiltonian H)
          backward pass -> credit flows child -> parent via chain rule

        attribution[i] = seed[i]
                       + sum_{j: parent(j)=i}  w(i,j) * attribution[j]

        w(i,j) = ||x_i - x_j|| * exp(max(lambda_j, 0))
          ||x_i - x_j|| -- phase-space displacement (analogous to dy/dx)
          exp(lambda_j)  -- amplification if child diverged (local Jacobian)

        Frames with high attribution are causal leverage points: the moments
        in execution most responsible for the final outcome.

        seed signal options:
          None   -> normalised Hamiltonian H = K + U
          custom -> any per-frame scalar array (e.g. 1.0 at bug frames)

        Returns ndarray shape (N,) aligned with self.records.
        """
        import math as _math
        if len(self.records) < 2:
            return np.zeros(len(self.records))

        M = self.to_matrix()
        N = len(self.records)
        lambdas = self.lyapunov_spectrum()

        if signal is None:
            particles = self.to_particles()
            H = np.array([p.hamiltonian for p in particles], dtype=float)
            H_range = H.max() - H.min()
            seed = (H - H.min()) / (H_range if H_range > 0 else 1.0)
        else:
            seed = np.asarray(signal, dtype=float)

        ci_to_idx = {r.call_index: i for i, r in enumerate(self.records)}
        children: dict = {i: [] for i in range(N)}
        for i, rec in enumerate(self.records):
            p_ci = rec.parent_call_index
            if p_ci >= 0 and p_ci in ci_to_idx:
                children[ci_to_idx[p_ci]].append(i)

        order = np.argsort([r.call_index for r in self.records])[::-1]
        attribution = seed.copy()
        for i in order:
            for j in children[int(i)]:
                disp = float(np.linalg.norm(M[j] - M[int(i)]))
                amp  = _math.exp(max(float(lambdas[j]), 0.0))
                attribution[int(i)] += disp * amp * attribution[j]

        return attribution

    def plot_attribution(
        self,
        path: str = "trace_attribution.png",
        signal=None,
        temperature: float = 1.0,
        max_arrows: int = 200,
        title: str = "Causal Attribution — Backprop Through the Call Tree",
    ) -> None:
        """
        Visualise causal attribution on the phase-space scatter.

        Point colour and size encode attribution score (bright/large = high
        causal leverage).  Arrows flow child -> parent (the backward pass),
        thickness proportional to credit magnitude on that edge.

        High-attribution frames are the execution gradient hotspots:
        where a small perturbation would propagate farthest downstream.
        """
        import matplotlib.pyplot as plt
        import matplotlib
        import math as _math

        coords = self.project_pca(k=2)
        x, y = coords[:, 0], coords[:, 1]
        fn_names = sorted({r.fn_name for r in self.records})

        attribution = self.causal_attribution(signal=signal, temperature=temperature)
        attr_max  = attribution.max()
        attr_norm = attribution / (attr_max if attr_max > 0 else 1.0)

        M = self.to_matrix()
        lambdas = self.lyapunov_spectrum()
        ci_to_idx = {r.call_index: i for i, r in enumerate(self.records)}

        arrow_data = []
        for i, rec in enumerate(self.records):
            p_ci = rec.parent_call_index
            if p_ci < 0 or p_ci not in ci_to_idx:
                continue
            pi   = ci_to_idx[p_ci]
            disp = float(np.linalg.norm(M[i] - M[pi]))
            amp  = _math.exp(max(float(lambdas[i]), 0.0))
            w    = disp * amp * float(attr_norm[i])
            arrow_data.append((float(x[pi]), float(y[pi]),
                               float(x[i]),  float(y[i]), w))

        arrow_data.sort(key=lambda a: -a[4])
        arrow_data = arrow_data[:max_arrows]

        fig, ax = plt.subplots(figsize=(12, 8))
        cmap_a = matplotlib.colormaps["plasma"]
        sizes  = 10 + 160 * attr_norm
        sc = ax.scatter(x, y, c=attr_norm, cmap=cmap_a,
                        s=sizes, alpha=0.85, linewidths=0,
                        vmin=0, vmax=1, zorder=3)
        plt.colorbar(sc, ax=ax,
                     label="Attribution (normalised) — causal leverage",
                     fraction=0.03)

        if arrow_data:
            w_max = max(a[4] for a in arrow_data) or 1.0
            for px, py, cx, cy, w in arrow_data:
                frac = w / w_max
                ax.annotate("", xy=(px, py), xytext=(cx, cy),
                            arrowprops=dict(arrowstyle="-|>",
                                            color=cmap_a(frac),
                                            lw=0.4 + 1.8 * frac,
                                            mutation_scale=5,
                                            alpha=0.3 + 0.65 * frac),
                            zorder=2)

        for fn in fn_names:
            idx = [i for i, r in enumerate(self.records) if r.fn_name == fn]
            ax.text(float(np.mean(x[idx])), float(np.mean(y[idx])),
                    fn, fontsize=8, ha="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black",
                              alpha=0.6, lw=0), zorder=5)

        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        top5 = np.argsort(attribution)[-5:][::-1]
        print(f"Saved: {path}  (attr [{attribution.min():.3f}, {attribution.max():.3f}])")
        print("  Top-5 causal frames:")
        print(f"  {'fn':<14} {'depth':>5}  {'call_idx':>8}  {'attribution':>12}")
        for i in top5:
            rec = self.records[i]
            print(f"  {rec.fn_name:<14} {rec.depth:>5}  {rec.call_index:>8}  {attribution[i]:>12.3f}")


    # ── energy ─────────────────────────────────────────────────────────────────

    def energy(self, idx_a: int, idx_b: int,
               weights: Optional[dict[str, float]] = None) -> float:
        """
        E(a, b) = Σ_v  w_v · ||view_v(a) − view_v(b)||²

        Low energy = high compatibility between frames a and b.
        weights selects which views participate in the measurement.
        """
        views = self.view_matrices()
        w = weights or {v: 1.0 for v in views}
        e = 0.0
        for name, mat in views.items():
            wv = w.get(name, 0.0)
            if wv != 0.0:
                diff = mat[idx_a] - mat[idx_b]
                e += wv * float(np.dot(diff, diff))
        return e

    def query(self, probe: "str | TraceRecord", top_k: int = 10,
              weights: Optional[dict[str, float]] = None) -> list[tuple[TraceRecord, float]]:
        """
        Find frames most compatible with a probe under the energy landscape.

        probe:   fn_name string  → use the centroid of that function's frames
                 TraceRecord     → use that record directly
        weights: view weights defining the energy landscape (measurement operator).
                 e.g. {"source": 1.0}            — collapse along source semantics only
                      {"struct": 1.0, "arg": 1.0} — structural + data flow

        Returns list of (TraceRecord, energy) sorted ascending (lowest energy first).
        """
        if not self.records:
            return []

        views = self.view_matrices()
        w = weights or {v: 1.0 for v in views}

        # build probe view vectors
        if isinstance(probe, str):
            fn_indices = [i for i, r in enumerate(self.records) if r.fn_name == probe]
            if not fn_indices:
                raise ValueError(f"No records for function '{probe}'")
            probe_vecs = {name: mat[fn_indices].mean(axis=0) for name, mat in views.items()}
        else:
            rec_idx = next((i for i, r in enumerate(self.records) if r is probe), None)
            if rec_idx is None:
                raise ValueError("probe TraceRecord not found in this PhaseTrace")
            probe_vecs = {name: mat[rec_idx] for name, mat in views.items()}

        scores = []
        for i, rec in enumerate(self.records):
            e = sum(
                w.get(name, 0.0) * float(np.dot(mat[i] - probe_vecs[name],
                                                  mat[i] - probe_vecs[name]))
                for name, mat in views.items()
                if w.get(name, 0.0) != 0.0
            )
            scores.append((rec, e))

        scores.sort(key=lambda x: x[1])
        return scores[:top_k]

    # ── projections ────────────────────────────────────────────────────────────

    def project_pca(self, k: int = 2,
                    weights: Optional[dict[str, float]] = None) -> np.ndarray:
        """Project blended view matrix to k dims via PCA. Returns (N, k) ndarray."""
        X = self.to_matrix(weights)
        if X.shape[0] < 2:
            return X[:, :k]
        X = X - X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        return X @ Vt[:k].T

    def project_umap(self, k: int = 2, n_neighbors: int = 15,
                     min_dist: float = 0.1,
                     weights: Optional[dict[str, float]] = None) -> np.ndarray:
        """Project via UMAP — preserves nonlinear manifold curvature. Returns (N, k) ndarray."""
        import umap
        X = self.to_matrix(weights)
        return umap.UMAP(n_components=k, n_neighbors=n_neighbors,
                         min_dist=min_dist, random_state=42).fit_transform(X)

    def project_tsne(self, k: int = 2, perplexity: float = 30.0,
                     n_iter: int = 1000, lr: float = 200.0,
                     weights: Optional[dict[str, float]] = None) -> np.ndarray:
        """Project via t-SNE — reveals local cluster topology. Returns (N, k) ndarray."""
        from sklearn.manifold import TSNE
        X = self.to_matrix(weights)
        return TSNE(n_components=k,
                    perplexity=min(perplexity, (len(self.records) - 1) / 3.0),
                    max_iter=n_iter, learning_rate=lr,
                    init="pca", random_state=42).fit_transform(X)

    def plot(
        self,
        path: str = "trace.png",
        color_by: str = "visits",   # "visits" | "depth" | "fn"
        title: str = "Phase-Space Trace",
        projection: str = "pca",    # "pca" | "umap" | "tsne"
        weights: Optional[dict[str, float]] = None,
    ) -> None:
        """
        Scatter plot of 2D projection.
        color_by:
          'visits'  — call frequency per function (basins appear as dense clusters)
          'depth'   — recursion depth (reveals curvature gradient)
          'fn'      — function identity (distinct color per function)
        projection:
          'pca'   — linear, fast; streaks show trajectory structure
          'umap'  — nonlinear, preserves global manifold curvature
          'tsne'  — t-SNE gradient descent; reveals local cluster topology
        weights:
          dict of view_name → float, e.g. {"source": 2.0, "struct": 0.5}
          Controls which views dominate the projection (energy landscape).
        Overflow frames marked with a red × overlay.
        Saved to `path`.
        """
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize  # noqa: F401

        if not self.records:
            print("PhaseTrace: no records to plot.")
            return

        if projection == "umap":
            coords = self.project_umap(k=2, weights=weights)
            axis_labels = ("UMAP 1", "UMAP 2")
        elif projection == "tsne":
            coords = self.project_tsne(k=2, weights=weights)
            axis_labels = ("t-SNE 1", "t-SNE 2")
        else:
            coords = self.project_pca(k=2, weights=weights)
            axis_labels = ("PC 1", "PC 2")
        x, y = coords[:, 0], coords[:, 1]

        fig, ax = plt.subplots(figsize=(9, 7))

        # ── color mapping ──────────────────────────────────────────────────────
        if color_by == "visits":
            visit_count = {r.fn_name: _call_counts.get(r.fn_name, 1) for r in self.records}
            c = np.array([math.log1p(visit_count[r.fn_name]) for r in self.records])
            sc = ax.scatter(x, y, c=c, cmap="plasma", alpha=0.7, s=18, linewidths=0)
            plt.colorbar(sc, ax=ax, label="log(visit count) — basin intensity")

        elif color_by == "depth":
            c = np.array([r.depth for r in self.records], dtype=float)
            sc = ax.scatter(x, y, c=c, cmap="viridis", alpha=0.7, s=18, linewidths=0)
            plt.colorbar(sc, ax=ax, label="call depth")

        elif color_by == "fn":
            fn_names = sorted({r.fn_name for r in self.records})
            fn_idx = {n: i for i, n in enumerate(fn_names)}
            c = np.array([fn_idx[r.fn_name] for r in self.records], dtype=float)
            cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))
            sc = ax.scatter(x, y, c=c, cmap=cmap, alpha=0.7, s=18,
                            vmin=-0.5, vmax=len(fn_names) - 0.5, linewidths=0)
            cbar = plt.colorbar(sc, ax=ax, ticks=range(len(fn_names)))
            cbar.ax.set_yticklabels(fn_names)
            cbar.set_label("function")

        else:
            ax.scatter(x, y, alpha=0.6, s=18)

        # ── overflow markers ───────────────────────────────────────────────────
        overflow_idx = [i for i, r in enumerate(self.records) if r.overflowed]
        if overflow_idx:
            ax.scatter(x[overflow_idx], y[overflow_idx],
                       marker="x", color="red", s=60, linewidths=1.5,
                       label=f"overflow ({len(overflow_idx)})", zorder=5)
            ax.legend(loc="upper right", fontsize=8)

        # ── annotations ───────────────────────────────────────────────────────
        fn_names_all = sorted({r.fn_name for r in self.records})
        for fn in fn_names_all:
            idx = [i for i, r in enumerate(self.records) if r.fn_name == fn]
            cx, cy = float(np.mean(x[idx])), float(np.mean(y[idx]))
            ax.text(cx, cy, fn, fontsize=7, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, lw=0))

        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.set_title(title)
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved: {path}  ({len(self.records)} frames, {len(fn_names_all)} functions)")

    def plot_energy(
        self,
        path: str = "trace_energy.png",
        projection: str = "pca",
        weights: Optional[dict[str, float]] = None,
        title: str = "Execution Energy Landscape",
        grid_res: int = 200,
    ) -> None:
        """
        Render the execution energy landscape as filled contours.

        E(x) = −log KDE(x)

        Low energy (cool colors) = dense attractor basins — stable, predictable,
          cheap to cache/prefetch.
        High energy (warm colors) = sparse ridges and saddle points — volatile,
          anomaly-prone, high information cost.

        Optimization insight: frames landing in high-energy regions signal
        unexpected execution paths — good candidates for targeted instrumentation,
        prefetch invalidation, or anomaly alerts.

        weights: same view-blending dict as plot(). Different weights reveal
                 different energy landscapes over the same frames.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        from scipy.stats import gaussian_kde

        if len(self.records) < 4:
            print("plot_energy: need at least 4 records.")
            return

        # ── project ────────────────────────────────────────────────────────────
        if projection == "umap":
            coords = self.project_umap(k=2, weights=weights)
            axis_labels = ("UMAP 1", "UMAP 2")
        elif projection == "tsne":
            coords = self.project_tsne(k=2, weights=weights)
            axis_labels = ("t-SNE 1", "t-SNE 2")
        else:
            coords = self.project_pca(k=2, weights=weights)
            axis_labels = ("PC 1", "PC 2")

        x, y = coords[:, 0], coords[:, 1]

        # ── KDE → energy grid ─────────────────────────────────────────────────
        kde = gaussian_kde(np.vstack([x, y]))

        margin = 0.15
        xr = x.max() - x.min()
        yr = y.max() - y.min()
        xi = np.linspace(x.min() - margin * xr, x.max() + margin * xr, grid_res)
        yi = np.linspace(y.min() - margin * yr, y.max() + margin * yr, grid_res)
        Xi, Yi = np.meshgrid(xi, yi)
        density = kde(np.vstack([Xi.ravel(), Yi.ravel()])).reshape(Xi.shape)

        # E = −log p;  clamp for numerical stability
        energy_grid = -np.log(np.clip(density, density[density > 0].min() * 0.1, None))

        # ── plot ───────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 7))

        # filled energy contours — diverging: cool=basin, warm=ridge
        cf = ax.contourf(Xi, Yi, energy_grid, levels=30,
                         cmap="RdYlBu_r", alpha=0.85, zorder=1)
        plt.colorbar(cf, ax=ax, label="E(x) = −log KDE  [low = basin, high = ridge]")

        # contour lines to show iso-energy curves (equipotential surfaces)
        ax.contour(Xi, Yi, energy_grid, levels=10,
                   colors="white", linewidths=0.4, alpha=0.4, zorder=2)

        # scatter: function identity
        fn_names = sorted({r.fn_name for r in self.records})
        fn_idx = {n: i for i, n in enumerate(fn_names)}
        import matplotlib
        cmap_pts = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))
        c = np.array([fn_idx[r.fn_name] for r in self.records], dtype=float)
        ax.scatter(x, y, c=c, cmap=cmap_pts, s=14, alpha=0.75, linewidths=0,
                   vmin=-0.5, vmax=len(fn_names) - 0.5, zorder=3)

        # basin centers — local energy minima per function
        for fn in fn_names:
            idx = [i for i, r in enumerate(self.records) if r.fn_name == fn]
            cx, cy = float(np.mean(x[idx])), float(np.mean(y[idx]))
            # find nearest grid point energy
            gx = int((cx - xi[0]) / (xi[1] - xi[0]))
            gy = int((cy - yi[0]) / (yi[1] - yi[0]))
            gx = np.clip(gx, 0, grid_res - 1)
            gy = np.clip(gy, 0, grid_res - 1)
            basin_e = energy_grid[gy, gx]
            ax.plot(cx, cy, "w^", markersize=8, zorder=5, markeredgecolor="k",
                    markeredgewidth=0.8)
            ax.text(cx, cy + yr * 0.04, f"{fn}\nE={basin_e:.2f}",
                    fontsize=6.5, ha="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black",
                              alpha=0.55, lw=0), zorder=6)

        # overflow markers
        overflow_idx = [i for i, r in enumerate(self.records) if r.overflowed]
        if overflow_idx:
            ax.scatter(x[overflow_idx], y[overflow_idx],
                       marker="x", color="yellow", s=60, linewidths=1.5,
                       label=f"overflow ({len(overflow_idx)})", zorder=7)
            ax.legend(loc="upper right", fontsize=8)

        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved: {path}  ({len(self.records)} frames, energy range "
              f"[{energy_grid.min():.2f}, {energy_grid.max():.2f}])")

    def plot_trajectories(
        self,
        path: str = "trace_traj.png",
        title: str = "Particle Trajectories in Phase Space",
        max_arrows: int = 300,
    ) -> None:
        """
        Draw parent→child arrows in 2D projected phase space.

        Arrow color = kinetic energy of the child (hot = fast, cool = slow).
        Circle = birth event.  X = decay (return).
        Width = mass (depth+1) — heavier particles draw thicker arrows.
        Reveals orbit structure: fib branches and collapses, inorder fractal walk,
        agent_step tight loop.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        from matplotlib.collections import LineCollection

        particles = self.to_particles()
        if not particles:
            return

        coords = self.project_pca(k=2)
        x, y = coords[:, 0], coords[:, 1]

        ke_vals = np.array([p.kinetic_energy for p in particles])
        ke_max = ke_vals.max() if ke_vals.max() > 0 else 1.0
        norm = mcolors.PowerNorm(gamma=0.4, vmin=0, vmax=ke_max)
        cmap = plt.colormaps["plasma"]

        fig, ax = plt.subplots(figsize=(11, 8))

        # faint scatter for context
        fn_names = sorted({r.fn_name for r in self.records})
        fn_idx = {n: i for i, n in enumerate(fn_names)}
        import matplotlib
        cmap_pts = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))
        c_pts = np.array([fn_idx[r.fn_name] for r in self.records], dtype=float)
        ax.scatter(x, y, c=c_pts, cmap=cmap_pts, s=8, alpha=0.25, linewidths=0,
                   vmin=-0.5, vmax=len(fn_names) - 0.5, zorder=1)

        # arrows: parent → child, throttled to max_arrows
        step = max(1, len(particles) // max_arrows)
        for i, p in enumerate(particles):
            if i % step != 0:
                continue
            if p.parent_idx < 0:
                continue
            xi, yi = float(x[p.parent_idx]), float(y[p.parent_idx])
            xj, yj = float(x[i]), float(y[i])
            if abs(xi - xj) < 1e-9 and abs(yi - yj) < 1e-9:
                continue
            color = cmap(norm(p.kinetic_energy))
            lw = min(0.5 + p.mass * 0.12, 2.5)
            ax.annotate("", xy=(xj, yj), xytext=(xi, yi),
                        arrowprops=dict(arrowstyle="-|>", color=color,
                                        lw=lw, mutation_scale=6),
                        zorder=2)

        # birth markers (root frames)
        roots = [i for i, p in enumerate(particles) if p.parent_idx < 0]
        ax.scatter(x[roots], y[roots], marker="o", s=55, color="lime",
                   edgecolors="k", linewidths=0.6, zorder=4, label="birth")

        # decay markers (leaf frames — no particle has them as parent)
        has_children = {p.parent_idx for p in particles if p.parent_idx >= 0}
        leaves = [i for i in range(len(particles)) if i not in has_children]
        ax.scatter(x[leaves], y[leaves], marker="x", s=40, color="red",
                   linewidths=1.0, zorder=4, label="decay")

        # colorbar for kinetic energy
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label="Kinetic energy  ½·mass·‖v‖²")

        # basin labels
        for fn in fn_names:
            idx = [i for i, r in enumerate(self.records) if r.fn_name == fn]
            cx, cy = float(np.mean(x[idx])), float(np.mean(y[idx]))
            ax.text(cx, cy, fn, fontsize=7, ha="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black",
                              alpha=0.55, lw=0), zorder=5)

        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved: {path}  ({len(particles)} particles, "
              f"{len(roots)} births, {len(leaves)} decays)")

    def plot_lifetimes(
        self,
        path: str = "trace_lifetimes.png",
        title: str = "Particle Lifetimes (Decay Spectrum)",
    ) -> None:
        """
        Lifetime histogram per function — like a radioactive decay spectrum.

        Short lifetime = unstable particle (base case, early return).
        Long lifetime  = stable heavy particle (deep computation).
        The shape reveals whether a function has one stable state or a
        mixture of fast/slow decay modes.
        """
        import matplotlib.pyplot as plt

        particles = self.to_particles()
        if not particles:
            return

        fn_names = sorted({p.fn_name for p in particles})
        import matplotlib
        cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))

        fig, axes = plt.subplots(len(fn_names), 1,
                                 figsize=(9, 3 * len(fn_names)), sharex=False)
        if len(fn_names) == 1:
            axes = [axes]

        for ax, fn, color_i in zip(axes, fn_names, range(len(fn_names))):
            lifetimes = [p.lifetime for p in particles if p.fn_name == fn]
            lt = np.array(lifetimes)
            median_lt = float(np.median(lt))
            mean_lt   = float(np.mean(lt))
            color = cmap(color_i / max(len(fn_names) - 1, 1))

            ax.hist(lt, bins=30, color=color, alpha=0.8, edgecolor="none")
            ax.axvline(median_lt, color="white", lw=1.5, linestyle="--",
                       label=f"τ½ = {median_lt:.3f} ms")
            ax.axvline(mean_lt,   color="yellow", lw=1.0, linestyle=":",
                       label=f"τ̄  = {mean_lt:.3f} ms")
            ax.set_title(f"{fn}  (n={len(lifetimes)})", fontsize=9)
            ax.set_xlabel("lifetime (ms)")
            ax.set_ylabel("count")
            ax.legend(fontsize=7)

        fig.suptitle(title, fontsize=11, y=1.01)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    def plot_hamiltonian(
        self,
        path: str = "trace_hamiltonian.png",
        title: str = "Execution Hamiltonian  H = K + U",
    ) -> None:
        """
        Plot K (kinetic), U (potential), and H (total) energy over call_index.

        Spikes in H reveal high-energy transition events — frames crossing
        basin ridges. Flat regions are stable attractor trajectories.
        Deep U troughs are the basin floors — the safest, most predictable
        regions to cache or prefetch.
        """
        import matplotlib.pyplot as plt

        particles = self.to_particles()
        if not particles:
            return

        # sort by call_index for a chronological view
        pts = sorted(particles, key=lambda p: p.record.call_index)
        t    = np.array([p.record.call_index for p in pts])
        K    = np.array([p.kinetic_energy    for p in pts])
        U    = np.array([p.potential_energy  for p in pts])
        H    = np.array([p.hamiltonian       for p in pts])

        fn_names = sorted({p.fn_name for p in pts})
        import matplotlib
        cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))
        fn_color = {fn: cmap(i / max(len(fn_names) - 1, 1))
                    for i, fn in enumerate(fn_names)}

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

        # top: K, U, H lines
        ax1.fill_between(t, U, alpha=0.25, color="steelblue", label="U (potential)")
        ax1.fill_between(t, K, alpha=0.25, color="tomato",    label="K (kinetic)")
        ax1.plot(t, H, lw=1.0, color="gold", alpha=0.9,       label="H = K+U")
        ax1.set_ylabel("Energy")
        ax1.legend(fontsize=8, loc="upper right")
        ax1.set_title(title)

        # bottom: function identity strip
        for i, p in enumerate(pts):
            ax2.axvspan(t[i] - 0.5, t[i] + 0.5, color=fn_color[p.fn_name],
                        alpha=0.6, lw=0)
        # legend patches
        from matplotlib.patches import Patch
        ax2.legend(handles=[Patch(color=fn_color[fn], label=fn) for fn in fn_names],
                   fontsize=8, loc="upper right")
        ax2.set_xlabel("call index (chronological)")
        ax2.set_ylabel("function")
        ax2.set_yticks([])

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved: {path}  (H range [{H.min():.2f}, {H.max():.2f}])")

    def plot_free_energy(
        self,
        path: str = "trace_free_energy.png",
        temperature: float = 1.0,
        grid_res: int = 200,
        title: Optional[str] = None,
    ) -> None:
        """
        Free energy landscape  F(x, T) = U(x) − T · S(x)

          U(x) = −log KDE(x)              potential energy (basin depth)
          S(x) = neighborhood entropy      local diversity of function identities
          T     = temperature              exploration–exploitation balance

        Low T → energy dominates  → deep basins are stable traps
        High T → entropy dominates → entropic traps dissolve, only true
                 attractors (low U AND low S) survive

        Centroid wells from self_centroids() are overlaid as gravitational
        potential contours — the mean-field self-consistent landscape.
        """
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde

        if len(self.records) < 4:
            print("plot_free_energy: need at least 4 records.")
            return

        coords = self.project_pca(k=2)
        x, y = coords[:, 0], coords[:, 1]
        fn_names = sorted({r.fn_name for r in self.records})
        fn_idx = {fn: i for i, fn in enumerate(fn_names)}
        n_fns = len(fn_names)

        # ── U: KDE potential ──────────────────────────────────────────────────
        kde = gaussian_kde(np.vstack([x, y]))
        margin = 0.15
        xr, yr = x.max() - x.min(), y.max() - y.min()
        xi = np.linspace(x.min() - margin * xr, x.max() + margin * xr, grid_res)
        yi = np.linspace(y.min() - margin * yr, y.max() + margin * yr, grid_res)
        Xi, Yi = np.meshgrid(xi, yi)
        grid_pts = np.vstack([Xi.ravel(), Yi.ravel()])
        density = kde(grid_pts).reshape(Xi.shape)
        U = -np.log(np.clip(density, density[density > 0].min() * 0.1, None))

        # ── S: local entropy from k-NN function-identity diversity ────────────
        k_nn = min(15, len(self.records) - 1)
        fn_labels = np.array([fn_idx[r.fn_name] for r in self.records])
        # For each grid point, find k nearest data points → entropy of fn labels
        S_flat = np.zeros(grid_pts.shape[1])
        for j in range(grid_pts.shape[1]):
            pt = grid_pts[:, j]
            dists = np.sum((coords - pt) ** 2, axis=1)
            nn_idx = np.argpartition(dists, k_nn)[:k_nn]
            nn_labels = fn_labels[nn_idx]
            counts = np.bincount(nn_labels, minlength=n_fns).astype(float)
            counts /= counts.sum()
            counts = counts[counts > 0]
            S_flat[j] = -float(np.sum(counts * np.log(counts)))
        S = S_flat.reshape(Xi.shape)

        F = U - temperature * S

        # ── self-consistent centroid wells (mean-field overlay) ───────────────
        centroids = self.self_centroids(coords=coords)

        # ── plot ──────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 7))

        cf = ax.contourf(Xi, Yi, F, levels=35, cmap="RdYlBu_r", alpha=0.88, zorder=1)
        plt.colorbar(cf, ax=ax,
                     label=f"F(x,T={temperature:.1f}) = U − {temperature:.1f}·S")
        ax.contour(Xi, Yi, F, levels=12,
                   colors="white", linewidths=0.35, alpha=0.4, zorder=2)

        # centroid wells — concentric dashed circles scaled by temperature
        for sc in centroids:
            r = sc.merge_radius()
            circle = plt.Circle(sc.center, r, fill=False,
                                linestyle="--", linewidth=1.2,
                                color="white", alpha=0.7, zorder=4)
            ax.add_patch(circle)
            ax.plot(*sc.center, "w^", markersize=9, zorder=5,
                    markeredgecolor="k", markeredgewidth=0.7)
            ax.text(sc.center[0], sc.center[1] + yr * 0.04,
                    f"{sc.fn_name}\nT={sc.temperature:.3f}",
                    fontsize=6.5, ha="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black",
                              alpha=0.6, lw=0), zorder=6)

        # scatter
        import matplotlib
        cmap_pts = matplotlib.colormaps.get_cmap("tab10").resampled(n_fns)
        c = np.array([fn_idx[r.fn_name] for r in self.records], dtype=float)
        ax.scatter(x, y, c=c, cmap=cmap_pts, s=12, alpha=0.6, linewidths=0,
                   vmin=-0.5, vmax=n_fns - 0.5, zorder=3)

        if title is None:
            title = f"Free Energy Landscape  F = U − {temperature:.1f}·S"
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved: {path}  (T={temperature:.2f}, "
              f"F range [{F.min():.2f}, {F.max():.2f}], "
              f"{len(centroids)} centroids)")

    def plot_bifurcation_diagram(
        self,
        path: str = "trace_bifurcation.png",
        T_min: float = 0.01,
        T_max: float = 5.0,
        n_steps: int = 60,
        merge_threshold: float = 1.2,
        title: str = "Bifurcation Diagram — Basin Merging vs Temperature",
    ) -> None:
        """
        Sweep temperature T. At each T, compute self-consistent centroids and
        detect basin merging: two centroids merge when their distance falls
        below merge_threshold · sqrt(T_A + T_B).

        Plot: x = temperature, y = centroid positions (PC1 coordinate).
        Lines that merge mark bifurcation events — the critical temperatures
        where distinct execution basins become indistinguishable.

        This is the execution-phase-space equivalent of a phase diagram.
        """
        import matplotlib.pyplot as plt

        if len(self.records) < 4:
            return

        coords = self.project_pca(k=2)
        fn_names = sorted({r.fn_name for r in self.records})
        import matplotlib
        cmap = matplotlib.colormaps.get_cmap("tab10").resampled(len(fn_names))
        fn_color = {fn: cmap(i / max(len(fn_names) - 1, 1))
                    for i, fn in enumerate(fn_names)}

        T_values = np.geomspace(T_min, T_max, n_steps)

        # for each T: compute centroids, apply merging, record positions
        # track as list of (T, [{fn_name, cx, cy, merged_into}])
        history: list[tuple[float, list[dict]]] = []

        for T in T_values:
            # recompute with temperature-scaled self-consistent centroids
            base = self.self_centroids(coords=coords)
            # scale temperatures by T (T acts as a multiplier on intrinsic spread)
            scaled = [SelfCentroid(sc.fn_name, sc.center.copy(),
                                   sc.temperature * T, sc.mass)
                      for sc in base]
            # greedy merge: repeatedly merge closest pair if within threshold
            active = list(scaled)
            changed = True
            while changed and len(active) > 1:
                changed = False
                best_dist, best_i, best_j = np.inf, -1, -1
                for i in range(len(active)):
                    for j in range(i + 1, len(active)):
                        d = float(np.linalg.norm(
                            active[i].center - active[j].center))
                        threshold = merge_threshold * math.sqrt(
                            active[i].temperature + active[j].temperature)
                        if d < threshold and d < best_dist:
                            best_dist, best_i, best_j = d, i, j
                if best_i >= 0:
                    # merge j into i: mass-weighted center
                    a, b = active[best_i], active[best_j]
                    new_mass = a.mass + b.mass
                    new_center = (a.center * a.mass + b.center * b.mass) / new_mass
                    new_temp = (a.temperature * a.mass +
                                b.temperature * b.mass) / new_mass
                    new_name = f"{a.fn_name}+{b.fn_name}"
                    active[best_i] = SelfCentroid(new_name, new_center,
                                                   new_temp, new_mass)
                    active.pop(best_j)
                    changed = True

            history.append((T, [{"name": sc.fn_name, "cx": sc.center[0],
                                  "cy": sc.center[1]} for sc in active]))

        # ── plot ──────────────────────────────────────────────────────────────
        fig, (ax_pc1, ax_count) = plt.subplots(
            2, 1, figsize=(11, 7), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]})

        # track trajectories: basin_name → list of (T, cx) points
        trajectories: dict[str, list[tuple[float, float]]] = {}
        for T, basins in history:
            for b in basins:
                trajectories.setdefault(b["name"], []).append((T, b["cx"]))

        for name, pts_list in trajectories.items():
            Ts, cxs = zip(*pts_list)
            # color by first component function name
            base_fn = name.split("+")[0]
            color = fn_color.get(base_fn, "gray")
            lw = 2.0 if "+" not in name else 1.0
            ls = "-" if "+" not in name else "--"
            ax_pc1.plot(Ts, cxs, color=color, lw=lw, ls=ls,
                        label=name if name in fn_names else None)

        # mark bifurcation events: where basin count drops
        counts = [len(basins) for _, basins in history]
        Ts_arr = np.array([T for T, _ in history])
        for i in range(1, len(counts)):
            if counts[i] < counts[i - 1]:
                T_crit = float(Ts_arr[i])
                ax_pc1.axvline(T_crit, color="yellow", lw=1.0,
                               alpha=0.7, linestyle=":")
                ax_pc1.text(T_crit, ax_pc1.get_ylim()[0] if i > 1 else 0,
                            f" T={T_crit:.2f}", fontsize=6, color="yellow",
                            va="bottom")

        ax_pc1.set_ylabel("Centroid position (PC 1)")
        ax_pc1.set_title(title)
        ax_pc1.legend(fontsize=8)

        # basin count vs T
        ax_count.step(Ts_arr, counts, where="post", color="white", lw=1.5)
        ax_count.fill_between(Ts_arr, counts, step="post",
                              alpha=0.3, color="steelblue")
        ax_count.set_xlabel("Temperature T")
        ax_count.set_ylabel("# basins")
        ax_count.set_xscale("log")

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        # report bifurcation temperatures
        bif_Ts = [float(Ts_arr[i]) for i in range(1, len(counts))
                  if counts[i] < counts[i - 1]]
        print(f"Saved: {path}  "
              f"({len(fn_names)} initial basins → {counts[-1]} at T={T_max:.1f}, "
              f"bifurcations at T={[f'{t:.3f}' for t in bif_Ts]})")

    def plot_self_boundary(
        self,
        path: str = "trace_self_boundary.png",
        temperature: float = 1.0,
        grid_res: int = 200,
        edge_sigma: float = 2.5,
        edge_percentile: float = 75.0,
        title: Optional[str] = None,
    ) -> None:
        """
        Self-boundary map using image-processing edge detection on F(x,T).

        The free energy landscape F is treated as a grayscale image.
        Sobel filters find the ridges between basins — these ARE the
        separatrices, the Markov blanket / self-boundary of each attractor.

        Layers (bottom to top):
          1.  F(x,T) filled contour background
          2.  Gradient magnitude |∇F| as a warm heatmap overlay:
              bright = steep ridge = hot edge = separatrix
          3.  Canny-like contour: threshold at edge_percentile of |∇F|
              This is the detected separatrix as a crisp curve.
          4.  Scatter points colored by Lyapunov λ (red=unstable, blue=stable)
              and SIZED by their interpolated |∇F| proximity:
              large dot = frame is sitting right on the hot edge.
          5.  Basin centroid markers (▲).

        The "hot edge time tracer" view:
          Each frame carries both λ (is it diverging?) and its edge proximity
          (is it near the separatrix?).  Frames that are red AND large are
          genuinely at the self-boundary — the most interesting moments in
          execution.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        from scipy.stats import gaussian_kde
        from scipy.ndimage import gaussian_filter, sobel
        from scipy.interpolate import RegularGridInterpolator

        if len(self.records) < 4:
            print("plot_self_boundary: need at least 4 records.")
            return

        coords = self.project_pca(k=2)
        x, y = coords[:, 0], coords[:, 1]
        fn_names = sorted({r.fn_name for r in self.records})
        n_fns = len(fn_names)
        fn_idx = {fn: i for i, fn in enumerate(fn_names)}

        xr = float(x.max() - x.min()) or 1.0
        yr = float(y.max() - y.min()) or 1.0
        margin = 0.15

        # ── Free energy grid F(x, T) ─────────────────────────────────────────
        kde = gaussian_kde(np.vstack([x, y]))
        xi_grid = np.linspace(x.min() - margin * xr,
                               x.max() + margin * xr, grid_res)
        yi_grid = np.linspace(y.min() - margin * yr,
                               y.max() + margin * yr, grid_res)
        Xi, Yi = np.meshgrid(xi_grid, yi_grid)
        grid_pts = np.vstack([Xi.ravel(), Yi.ravel()])

        density = kde(grid_pts).reshape(Xi.shape)
        U = -np.log(np.clip(density,
                            density[density > 0].min() * 0.1, None))

        k_nn = min(15, len(self.records) - 1)
        fn_labels = np.array([fn_idx[r.fn_name] for r in self.records])
        S_flat = np.zeros(grid_pts.shape[1])
        for j in range(grid_pts.shape[1]):
            pt = grid_pts[:, j]
            dists = np.sum((coords - pt) ** 2, axis=1)
            nn_idx = np.argpartition(dists, k_nn)[:k_nn]
            cnts = np.bincount(fn_labels[nn_idx],
                               minlength=n_fns).astype(float)
            cnts /= cnts.sum()
            cnts = cnts[cnts > 0]
            S_flat[j] = -float(np.sum(cnts * np.log(cnts)))
        F = U - temperature * S_flat.reshape(Xi.shape)

        # ── Sobel edge detection on F ─────────────────────────────────────────
        # Smooth first to suppress noise (standard Canny pre-processing)
        F_smooth = gaussian_filter(F, sigma=edge_sigma)

        # Sobel in each axis — axis 0 = rows (y), axis 1 = cols (x)
        edge_y = sobel(F_smooth, axis=0)
        edge_x = sobel(F_smooth, axis=1)
        grad_mag = np.hypot(edge_x, edge_y)
        grad_mag_norm = grad_mag / (grad_mag.max() + 1e-12)

        # Edge threshold: Canny-like — anything above edge_percentile is "hot"
        edge_thresh = float(np.percentile(grad_mag_norm, edge_percentile))

        # ── Per-frame edge proximity via interpolation ────────────────────────
        # RegularGridInterpolator expects (row, col) = (y, x) ordering
        interp = RegularGridInterpolator(
            (yi_grid, xi_grid), grad_mag_norm,
            method="linear", bounds_error=False, fill_value=0.0,
        )
        # query at each frame's (y, x) position
        frame_edge_prox = interp(np.column_stack([y, x]))
        frame_edge_prox = np.clip(frame_edge_prox, 0.0, 1.0)

        # ── Lyapunov spectrum ─────────────────────────────────────────────────
        lambdas = self.lyapunov_spectrum()
        lam_abs = max(float(np.abs(lambdas).max()), 1e-3)

        # ── Plot ──────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(12, 8))

        # Layer 1: F background
        cf = ax.contourf(Xi, Yi, F, levels=30, cmap="Blues_r",
                         alpha=0.60, zorder=1)
        plt.colorbar(cf, ax=ax,
                     label=f"F(x, T={temperature:.1f}) = U − {temperature:.1f}·S",
                     fraction=0.03, pad=0.01)

        # Layer 2: gradient magnitude heatmap (the "hot edge" field)
        ax.contourf(Xi, Yi, grad_mag_norm,
                    levels=20, cmap="YlOrRd", alpha=0.38, zorder=2)

        # Layer 3: detected separatrix ridge (Canny-like threshold contour)
        ax.contour(Xi, Yi, grad_mag_norm, levels=[edge_thresh],
                   colors=["gold"], linewidths=2.0, alpha=0.95,
                   zorder=4, linestyles="-")
        ax.plot([], [], color="gold", lw=2.0,
                label=f"separatrix edge  (|∇F| ≥ p{edge_percentile:.0f})")

        # Layer 4: scatter — color=Lyapunov, size=edge proximity
        # s_base + s_scale * proximity  →  large dots ON the hot edge
        s_base, s_scale = 12.0, 80.0
        pt_sizes = s_base + s_scale * frame_edge_prox

        norm_lam = mcolors.TwoSlopeNorm(
            vcenter=0.0, vmin=-lam_abs, vmax=lam_abs)
        sc_pts = ax.scatter(x, y, c=lambdas, cmap="RdBu_r",
                            norm=norm_lam, s=pt_sizes,
                            alpha=0.88, linewidths=0, zorder=5)
        cbar2 = plt.colorbar(sc_pts, ax=ax,
                             label="Lyapunov λ  (red=unstable, blue=stable)",
                             fraction=0.03, pad=0.08)

        # Dummy scatter for size legend
        for prox_val, label in [(0.1, "low proximity"), (1.0, "on edge")]:
            ax.scatter([], [], c="gray",
                       s=s_base + s_scale * prox_val,
                       alpha=0.7, label=f"pt size ~ |∇F|  ({label})")

        # Layer 5: basin centroid markers
        centroids = self.self_centroids(coords=coords)
        for sc in centroids:
            ax.plot(*sc.center, "w^", markersize=11, zorder=7,
                    markeredgecolor="k", markeredgewidth=0.8)
            ax.text(sc.center[0], sc.center[1] + yr * 0.04,
                    sc.fn_name, fontsize=7, ha="center", color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black",
                              alpha=0.65, lw=0), zorder=8)

        if title is None:
            title = (f"Self-Boundary Map  T={temperature:.1f}  —  "
                     "Sobel Separatrix · Lyapunov · Hot-Edge Proximity")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        n_hot = int((frame_edge_prox >= np.percentile(frame_edge_prox, 75)).sum())
        print(f"Saved: {path}  (T={temperature:.2f}, "
              f"{len(centroids)} basins, "
              f"edge thresh={edge_thresh:.3f}, "
              f"prox ∈ [{frame_edge_prox.min():.3f}, {frame_edge_prox.max():.3f}], "
              f"{n_hot} frames in top-quartile edge proximity, "
              f"λ ∈ [{lambdas.min():.3f}, {lambdas.max():.3f}])")

    def plot_persistence(
        self,
        path: str = "trace_persistence.png",
        temperature: float = 1.0,
        grid_res: int = 200,
        title: Optional[str] = None,
    ) -> None:
        """
        Persistence diagram of F(x,T) — the topological fingerprint.

        Computes 0-dimensional persistent homology via sublevel-set sweep:

          Sweep threshold t from F_min → F_max.
          At each t, the sublevel set {F < t} gains new connected components
          (basin "births") and loses them as they merge ("deaths").

          Result: a set of (birth, death) pairs — one per basin.

        Interpretation:
          persistence = death − birth  (distance from diagonal)
          high persistence → major, robust basin  (real structure)
          low persistence  → micro-basin, noise, transient sub-region

        The three function basins (fib, inorder, agent_step) should appear
        as three prominent outliers far from the diagonal.  Fine structure
        (fib branches, depth shells) appears as a near-diagonal cloud.

        This is the "all scales at once" reading of the Gaussian σ sweep:
        rather than choosing an aperture, topology extracts every scale
        simultaneously and ranks features by their persistence.

        Implementation: union-find on the grid sorted by F value (Elder Rule).
        No external TDA library required — pure numpy + scipy.
        """
        import matplotlib.pyplot as plt
        import matplotlib
        from scipy.stats import gaussian_kde

        if len(self.records) < 4:
            print("plot_persistence: need at least 4 records.")
            return

        coords = self.project_pca(k=2)
        x, y = coords[:, 0], coords[:, 1]
        fn_names = sorted({r.fn_name for r in self.records})
        n_fns = len(fn_names)
        fn_idx = {fn: i for i, fn in enumerate(fn_names)}

        xr = float(x.max() - x.min()) or 1.0
        yr = float(y.max() - y.min()) or 1.0
        margin = 0.15

        # ── Compute F grid ────────────────────────────────────────────────────
        kde = gaussian_kde(np.vstack([x, y]))
        xi_grid = np.linspace(x.min() - margin * xr,
                               x.max() + margin * xr, grid_res)
        yi_grid = np.linspace(y.min() - margin * yr,
                               y.max() + margin * yr, grid_res)
        Xi, Yi = np.meshgrid(xi_grid, yi_grid)
        grid_pts = np.vstack([Xi.ravel(), Yi.ravel()])

        density = kde(grid_pts).reshape(Xi.shape)
        U = -np.log(np.clip(density,
                            density[density > 0].min() * 0.1, None))

        k_nn = min(15, len(self.records) - 1)
        fn_labels = np.array([fn_idx[r.fn_name] for r in self.records])
        S_flat = np.zeros(grid_pts.shape[1])
        for j in range(grid_pts.shape[1]):
            pt = grid_pts[:, j]
            dists = np.sum((coords - pt) ** 2, axis=1)
            nn_idx = np.argpartition(dists, k_nn)[:k_nn]
            cnts = np.bincount(fn_labels[nn_idx],
                               minlength=n_fns).astype(float)
            cnts /= cnts.sum()
            cnts = cnts[cnts > 0]
            S_flat[j] = -float(np.sum(cnts * np.log(cnts)))
        F = U - temperature * S_flat.reshape(Xi.shape)

        # ── 0D Persistent Homology via union-find (Elder Rule) ────────────────
        rows, cols = F.shape
        N = rows * cols
        flat_f = F.ravel()

        parent = np.arange(N)
        uf_rank = np.zeros(N, dtype=int)
        birth = flat_f.copy()   # each cell born at its own F value

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> tuple[int, int]:
            """Elder Rule: lower-birth component survives. Returns (survivor, absorbed)."""
            ra, rb = find(a), find(b)
            if ra == rb:
                return ra, -1
            if birth[ra] > birth[rb]:
                ra, rb = rb, ra          # ra is now the elder (lower birth)
            # ra survives, rb is absorbed
            if uf_rank[ra] < uf_rank[rb]:
                ra, rb = rb, ra
                if birth[ra] > birth[rb]:
                    ra, rb = rb, ra
            if uf_rank[ra] == uf_rank[rb]:
                uf_rank[ra] += 1
            parent[rb] = ra
            return ra, rb

        order = np.argsort(flat_f)
        active: set[int] = set()
        pairs: list[tuple[float, float, float, float]] = []  # (birth, death, cx, cy)

        for idx in order:
            idx = int(idx)
            r, c = divmod(idx, cols)
            active.add(idx)

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nidx = nr * cols + nc
                    if nidx in active:
                        _, absorbed = union(idx, nidx)
                        if absorbed >= 0:
                            b = float(birth[absorbed])
                            d = float(flat_f[idx])
                            ab_r, ab_c = divmod(absorbed, cols)
                            pairs.append((b, d,
                                          float(xi_grid[ab_c]),
                                          float(yi_grid[ab_r])))

        # Surviving (essential) components — pair with F_max
        f_max = float(flat_f.max())
        seen_roots: set[int] = set()
        for idx in range(N):
            root = find(idx)
            if root not in seen_roots:
                seen_roots.add(root)
                b = float(birth[root])
                ab_r, ab_c = divmod(root, cols)
                pairs.append((b, f_max,
                               float(xi_grid[ab_c]),
                               float(yi_grid[ab_r])))

        pairs_arr = np.array([(b, d) for b, d, _, _ in pairs])
        persistence = pairs_arr[:, 1] - pairs_arr[:, 0]

        # ── Colour each point by nearest function basin ───────────────────────
        centroids = self.self_centroids(coords=coords)
        centroid_centers = np.array([sc.center for sc in centroids])
        centroid_fns = [sc.fn_name for sc in centroids]
        cmap_fn = matplotlib.colormaps.get_cmap("tab10").resampled(n_fns)
        fn_color = {fn: cmap_fn(i / max(n_fns - 1, 1))
                    for i, fn in enumerate(fn_names)}

        pair_colors = []
        for b, d, cx, cy in pairs:
            pt = np.array([cx, cy])
            if len(centroid_centers) > 0:
                nearest_fn = centroid_fns[
                    int(np.argmin(np.linalg.norm(centroid_centers - pt, axis=1)))]
            else:
                nearest_fn = fn_names[0]
            pair_colors.append(fn_color.get(nearest_fn.split("+")[0], "gray"))

        # ── Plot ──────────────────────────────────────────────────────────────
        fig, (ax_pd, ax_bar) = plt.subplots(
            1, 2, figsize=(14, 6),
            gridspec_kw={"width_ratios": [3, 1]})

        bvals = pairs_arr[:, 0]
        dvals = pairs_arr[:, 1]
        diag_lo = float(bvals.min())
        diag_hi = float(dvals.max())

        # diagonal (features ON the diagonal have zero persistence = noise)
        ax_pd.plot([diag_lo, diag_hi], [diag_lo, diag_hi],
                   "w--", lw=1.0, alpha=0.5, zorder=1)

        p_norm = persistence / (persistence.max() + 1e-9)
        sizes  = 12 + 180 * p_norm

        ax_pd.scatter(bvals, dvals, c=pair_colors, s=sizes,
                      alpha=0.75, linewidths=0.4,
                      edgecolors="white", zorder=3)

        # Annotate top-persistence features
        for ti in np.argsort(persistence)[-6:]:
            b, d, _, _ = pairs[ti]
            ax_pd.annotate(f"p={persistence[ti]:.2f}",
                           xy=(b, d), xytext=(4, 4),
                           textcoords="offset points",
                           fontsize=6.5, color="white",
                           bbox=dict(boxstyle="round,pad=0.15",
                                     fc="black", alpha=0.55, lw=0))

        for fn in fn_names:
            ax_pd.scatter([], [], color=fn_color[fn], s=60,
                          label=fn, edgecolors="white", linewidths=0.4)
        ax_pd.legend(fontsize=8, loc="lower right")
        ax_pd.set_xlabel("Birth  F(x)")
        ax_pd.set_ylabel("Death  F(x)")
        ax_pd.set_title("Persistence Diagram  (distance from diagonal = robustness)")

        # Persistence bar chart — top 20 features
        top_n = min(20, len(persistence))
        top_order = np.argsort(persistence)[::-1][:top_n]
        sorted_p = persistence[top_order]
        sorted_c = [pair_colors[i] for i in top_order]
        ax_bar.barh(range(top_n), sorted_p[::-1],
                    color=sorted_c[::-1], alpha=0.85)
        ax_bar.axvline(float(np.percentile(persistence, 90)),
                       color="gold", lw=1.2, linestyle="--",
                       label="p90 threshold")
        ax_bar.legend(fontsize=7)
        ax_bar.set_xlabel("Persistence  (death − birth)")
        ax_bar.set_title("Feature ranking")
        ax_bar.yaxis.set_visible(False)

        if title is None:
            title = (f"Persistent Homology of F(x, T={temperature:.1f})  "
                     "— Topological Skeleton of Execution Phase Space")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        n_sig = int((persistence > np.percentile(persistence, 90)).sum())
        print(f"Saved: {path}  (T={temperature:.2f}, "
              f"{len(pairs)} features, "
              f"{n_sig} high-persistence, "
              f"max persistence={persistence.max():.3f})")


# ── demo ───────────────────────────────────────────────────────────────────────

@dataclass
class TreeNode:
    val: int
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None


def build_tree(vals: list[int]) -> Optional[TreeNode]:
    """Build a balanced BST from sorted list."""
    if not vals:
        return None
    mid = len(vals) // 2
    return TreeNode(vals[mid], build_tree(vals[:mid]), build_tree(vals[mid + 1:]))


def demo() -> None:
    pt = PhaseTrace()
    set_trace(pt)

    # ── fib: spiral into base-case basin ──────────────────────────────────────
    memo: dict[int, int] = {}

    @trace(max_depth=20)
    def fib(n: int) -> int:
        if n in memo:
            return memo[n]
        if n <= 1:
            return n
        result = fib(n - 1) + fib(n - 2)
        memo[n] = result
        return result

    for i in range(18):
        fib(i)

    # ── tree traversal: fractal walk ──────────────────────────────────────────
    tree = build_tree(list(range(63)))

    @trace(max_depth=20)
    def inorder(node: Optional[TreeNode]) -> list[int]:
        if node is None:
            return []
        return inorder(node.left) + [node.val] + inorder(node.right)

    inorder(tree)

    # ── agent loop: recurrent basin ───────────────────────────────────────────
    @trace(max_depth=20)
    def agent_step(intent: str, energy: float, tick: int) -> dict:
        if tick <= 0 or energy < 0.05:
            return {"done": True}
        next_intent = "clarify" if energy > 0.5 else "summarize"
        return agent_step(next_intent, energy * 0.85, tick - 1)

    agent_step("search", 1.0, 12)
    agent_step("clarify", 0.9, 10)
    agent_step("reflect", 0.7, 8)

    print(f"Collected {len(pt.records)} frame records.")

    # standard projections
    pt.plot("trace_visits.png",    color_by="visits", title="Phase-Space: Basin Intensity (visit frequency)")
    pt.plot("trace_depth.png",     color_by="depth",  title="Phase-Space: Recursion Depth Gradient")
    pt.plot("trace_fn.png",        color_by="fn",     title="Phase-Space: Function Identity (PCA)")
    pt.plot("trace_fn_umap.png",   color_by="fn",     title="Phase-Space: Function Identity (UMAP)",  projection="umap")
    pt.plot("trace_fn_tsne.png",   color_by="fn",     title="Phase-Space: Function Identity (t-SNE)", projection="tsne")
    pt.plot("trace_depth_umap.png", color_by="depth", title="Phase-Space: Depth Gradient (UMAP)",     projection="umap")

    # weighted projections — different energy landscapes, different collapse
    pt.plot("trace_source_only.png",   color_by="fn", projection="pca",
            title="Collapse: source semantics only",
            weights={"source": 1.0, "struct": 0.0, "temporal": 0.0, "arg": 0.0})
    pt.plot("trace_struct_only.png",   color_by="fn", projection="pca",
            title="Collapse: execution structure only",
            weights={"source": 0.0, "struct": 1.0, "temporal": 0.0, "arg": 0.0})
    pt.plot("trace_temporal_only.png", color_by="fn", projection="pca",
            title="Collapse: temporal sequence only",
            weights={"source": 0.0, "struct": 0.0, "temporal": 1.0, "arg": 0.0})

    # energy landscapes — same data, different measurement operators
    pt.plot_energy("energy_pca.png",  projection="pca",
                   title="Energy Landscape (PCA, all views)")
    pt.plot_energy("energy_umap.png", projection="umap",
                   title="Energy Landscape (UMAP, all views)")
    pt.plot_energy("energy_source.png", projection="pca",
                   weights={"source": 1.0, "struct": 0.0, "temporal": 0.0, "arg": 0.0},
                   title="Energy Landscape: source semantics only")
    pt.plot_energy("energy_struct.png", projection="pca",
                   weights={"source": 0.0, "struct": 1.0, "temporal": 0.0, "arg": 0.0},
                   title="Energy Landscape: execution structure only")

    # particle physics plots
    pt.plot_trajectories("trace_traj.png",
                         title="Particle Trajectories — Births, Decays, Kinetic Energy")
    pt.plot_lifetimes("trace_lifetimes.png")
    pt.plot_hamiltonian("trace_hamiltonian.png")

    # free energy landscape at three temperatures
    pt.plot_free_energy("trace_free_energy_cold.png",  temperature=0.1,
                        title="Free Energy Landscape  T=0.1 (cold — basins dominate)")
    pt.plot_free_energy("trace_free_energy_warm.png",  temperature=1.0,
                        title="Free Energy Landscape  T=1.0 (balanced)")
    pt.plot_free_energy("trace_free_energy_hot.png",   temperature=3.0,
                        title="Free Energy Landscape  T=3.0 (hot — entropy dissolves basins)")

    # bifurcation diagram
    pt.plot_bifurcation_diagram("trace_bifurcation.png")

    # self-boundary maps — temperature sweep at balanced T=1.0
    pt.plot_self_boundary("trace_self_boundary_cold.png", temperature=0.1,
                          title="Self-Boundary Map  T=0.1  —  cold: hard boundaries")
    pt.plot_self_boundary("trace_self_boundary_warm.png", temperature=1.0,
                          title="Self-Boundary Map  T=1.0  —  balanced separatrix")
    pt.plot_self_boundary("trace_self_boundary_hot.png",  temperature=3.0,
                          title="Self-Boundary Map  T=3.0  —  hot: boundaries dissolve")

    # multi-scale separatrix atlas — same T, varying Gaussian aperture σ
    # small σ  → fine-grained: sees sub-basin micro-boundaries (fib branches, depth shells)
    # large σ  → coarse-grained: sees only major algorithm-identity ridges
    for sigma, label in [
        (0.5,  "fine   — sub-basin micro-boundaries"),
        (2.5,  "medium — balanced (default)"),
        (6.0,  "coarse — major algorithm-identity ridges only"),
    ]:
        tag = f"{sigma:.1f}".replace(".", "p")
        pt.plot_self_boundary(
            f"trace_self_boundary_sigma{tag}.png",
            temperature=1.0,
            edge_sigma=sigma,
            title=f"Self-Boundary  σ={sigma}  ({label})",
        )

    # persistent homology — topological fingerprint across all scales at once
    pt.plot_persistence("trace_persistence.png", temperature=1.0,
                        title="Persistent Homology — Topological Skeleton of Execution Phase Space")

    # causal attribution — backprop through the call tree
    pt.plot_attribution("trace_attribution.png")

    # Kuramoto phase synchronization
    pt.plot_phase_sync("trace_phase_sync.png")

    # joint criticality — lightning-bolt detector
    pt.plot_criticality("trace_criticality.png")

    # conjugate shadow manifold — annotate all frames with physics, then visualise
    pt.annotate_conjugate(temperature=1.0)
    pt.describe_conjugate(top_n=20)
    pt.plot_conjugate("trace_conjugate.png")

    # p-adic metric — Galois symmetry structure
    pt.plot_padic("trace_padic.png", p=2)

    # representation correlation — does arithmetic carry ≡ dynamical criticality?
    pt.plot_representation_correlation("trace_repr_corr.png", p=2)

    print("\n── Energy queries ─────────────────────────────────────────────────")

    for probe_fn, w, label in [
        ("fib",        {"source": 1.0},                   "semantic (what is fib?)"),
        ("agent_step", {"struct": 1.0, "arg": 1.0},       "structural+data (agent_step shape)"),
        ("inorder",    {"temporal": 1.0},                  "temporal (inorder sequence)"),
        ("fib",        {"source": 1.0, "struct": 1.0,
                        "temporal": 1.0, "arg": 1.0},     "full energy (fib, all views)"),
    ]:
        results = pt.query(probe_fn, top_k=5, weights=w)
        print(f"\n  probe='{probe_fn}'  weights={label}")
        print(f"  {'fn':<14} {'depth':>5}  {'call_idx':>8}  {'energy':>9}")
        for rec, e in results:
            print(f"  {rec.fn_name:<14} {rec.depth:>5}  {rec.call_index:>8}  {e:>9.5f}")


if __name__ == "__main__":
    demo()
