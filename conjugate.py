#!/usr/bin/env python
"""
conjugate.py — Stack Conjugate

The stack holds what the program is doing.
The conjugate holds what the program means, leaves behind,
or will need to become in order to return.

Three models unified:
  A. Return-trace  — conjugate carries inverse/cleanup actions
  B. Semantic shadow — conjugate carries meaning, labels, alternatives
  C. Overflow      — excess depth transitions to conjugate rather than crashing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional


# ── frame types ───────────────────────────────────────────────────────────────

@dataclass
class Frame:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    depth: int = 0

    def __repr__(self) -> str:
        args_str = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"Frame({self.name!r}[{self.depth}]{' ' + args_str if args_str else ''})"


@dataclass
class ConjugateFrame:
    """
    The shadow of a Frame.  Carries:
      - inverse: cleanup/undo action (return-trace model)
      - label:   semantic meaning    (shadow model)
      - alts:    alternatives not taken
      - energy:  confidence / activation level
      - summary: compressed text when frame overflowed

    Physics fields (populated by PhaseTrace.annotate_conjugate):
      - call_index:   position in the global call sequence
      - free_energy:  F = U − T·S at this frame's phase-space position
      - lyapunov:     local divergence rate λ (+ = near separatrix)
      - attribution:  causal leverage propagated backward through call tree
      - phase:        Kuramoto phase angle θ relative to basin centroid
      - criticality:  joint C(t) = (ρ · A · r)^(1/3) at this frame's time
    """
    name: str
    inverse: Optional[Callable[[], Any]] = None
    label: str = ""
    alts: list[str] = field(default_factory=list)
    energy: float = 1.0
    summary: str = ""
    overflowed: bool = False
    # physics annotation (filled in by PhaseTrace.annotate_conjugate)
    call_index: int = -1
    free_energy: float = float("nan")
    lyapunov: float = float("nan")
    attribution: float = float("nan")
    phase: float = float("nan")
    criticality: float = float("nan")

    def __repr__(self) -> str:
        parts = [f"{self.name!r}"]
        if self.label:
            parts.append(f"label={self.label!r}")
        if self.alts:
            parts.append(f"alts={self.alts}")
        if self.energy != 1.0:
            parts.append(f"energy={self.energy:.2f}")
        if self.overflowed:
            parts.append(f"summary={self.summary!r}")
        return f"ConjugateFrame({', '.join(parts)})"


# ── overflow hooks ─────────────────────────────────────────────────────────────

OverflowHook = Callable[[Frame, "ConjugateStack"], ConjugateFrame]


def default_overflow_hook(frame: Frame, stack: "ConjugateStack") -> ConjugateFrame:
    """Default: compress the frame into a summary string."""
    summary = f"overflowed:{frame.name}@depth{frame.depth}"
    return ConjugateFrame(
        name=frame.name,
        label="[compressed]",
        summary=summary,
        overflowed=True,
        energy=0.5,
    )


# ── main class ─────────────────────────────────────────────────────────────────

class ConjugateStack:
    """
    A paired stack system.

    stack    — active forward frames (what the program is doing)
    shadows  — ConjugateFrames paired 1-to-1 with stack (meaning / undo)
    overflow — ConjugateFrames for frames that exceeded max_depth

    When len(stack) >= max_depth, new pushes flow into overflow
    instead of raising RecursionError.
    """

    def __init__(
        self,
        max_depth: int = 16,
        overflow_hook: OverflowHook = default_overflow_hook,
        verbose: bool = True,
    ) -> None:
        self.max_depth = max_depth
        self.overflow_hook = overflow_hook
        self.verbose = verbose
        self.stack: list[Frame] = []
        self.shadows: list[ConjugateFrame] = []   # paired with stack
        self.overflow: list[ConjugateFrame] = []  # unpaired overflow material
        self._depth_counter: int = 0

    # ── core ops ───────────────────────────────────────────────────────────────

    def push(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        inverse: Optional[Callable[[], Any]] = None,
        label: str = "",
        alts: list[str] | None = None,
        energy: float = 1.0,
    ) -> ConjugateFrame:
        """
        Push a named frame onto the stack (or overflow to conjugate).
        Returns the ConjugateFrame that was created.
        """
        self._depth_counter += 1
        frame = Frame(name=name, args=args or {}, depth=self._depth_counter)

        if len(self.stack) >= self.max_depth:
            cf = self.overflow_hook(frame, self)
            self.overflow.append(cf)
            self._log(f"OVERFLOW  {frame!r} → {cf!r}")
            return cf

        cf = ConjugateFrame(
            name=name,
            inverse=inverse,
            label=label,
            alts=alts or [],
            energy=energy,
        )
        self.stack.append(frame)
        self.shadows.append(cf)
        self._log(f"PUSH      {frame!r}")
        return cf

    def pop(self) -> tuple[Frame, ConjugateFrame] | None:
        """Pop one frame, run its inverse if present."""
        if not self.stack:
            return None
        frame = self.stack.pop()
        cf = self.shadows.pop()
        self._log(f"POP       {frame!r}")
        if cf.inverse is not None:
            result = cf.inverse()
            self._log(f"INVERSE   {frame.name!r} → {result!r}")
        return frame, cf

    def unwind(self) -> list[tuple[Frame, ConjugateFrame]]:
        """Unwind the entire active stack, running inverses in LIFO order."""
        self._log("── unwind ──")
        results = []
        while self.stack:
            results.append(self.pop())
        return results

    def reintegrate(self) -> list[ConjugateFrame]:
        """
        Drain the overflow list in FIFO order and return it.
        These are the compressed / shadow frames from recursion that exceeded max_depth.
        """
        self._log("── reintegrate ──")
        restored = list(self.overflow)
        for cf in restored:
            self._log(f"REINTEGRATE {cf!r}")
        self.overflow.clear()
        return restored

    # ── inspection ────────────────────────────────────────────────────────────

    def describe(self) -> None:
        print(f"stack depth : {len(self.stack)} / {self.max_depth}")
        print(f"shadows     : {len(self.shadows)} frames")
        for f, s in zip(self.stack, self.shadows):
            print(f"  {f!r}")
            print(f"    ↳ {s!r}")
        if self.overflow:
            print(f"  overflow ({len(self.overflow)}):")
            for cf in self.overflow:
                print(f"    ↳ {cf!r}")

    @property
    def depth(self) -> int:
        return len(self.stack)

    def __repr__(self) -> str:
        return (
            f"ConjugateStack(depth={self.depth}/{self.max_depth}, "
            f"shadows={len(self.shadows)}, "
            f"overflow={len(self.overflow)})"
        )

    # ── context manager: auto-pop ─────────────────────────────────────────────

    def frame(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        inverse: Optional[Callable[[], Any]] = None,
        label: str = "",
        alts: list[str] | None = None,
        energy: float = 1.0,
    ) -> "_FrameContext":
        return _FrameContext(self, name, args, inv=inverse, lbl=label, alt=alts, nrg=energy)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)


class _FrameContext:
    def __init__(
        self,
        stack: ConjugateStack,
        name: str,
        args: dict[str, Any] | None,
        *,
        inv: Optional[Callable[[], Any]],
        lbl: str,
        alt: list[str] | None,
        nrg: float,
    ) -> None:
        self._stack = stack
        self._name = name
        self._args = args
        self._inv = inv
        self._lbl = lbl
        self._alt = alt
        self._nrg = nrg
        self._cf: ConjugateFrame | None = None

    def __enter__(self) -> ConjugateFrame:
        self._cf = self._stack.push(
            self._name, self._args,
            inverse=self._inv, label=self._lbl,
            alts=self._alt, energy=self._nrg,
        )
        return self._cf

    def __exit__(self, *_) -> None:
        if self._cf and not self._cf.overflowed:
            self._stack.pop()


# ── demo ───────────────────────────────────────────────────────────────────────

def demo_return_trace() -> None:
    print("═" * 60)
    print("MODEL A — return-trace (undo stack)")
    print("═" * 60)
    s = ConjugateStack(max_depth=8)

    state: list[str] = []

    s.push("open_file",  {"path": "/tmp/x"}, inverse=lambda: state.append("close_file"))
    s.push("lock_mutex", {},                 inverse=lambda: state.append("unlock_mutex"))
    s.push("begin_tx",   {},                 inverse=lambda: state.append("rollback_tx"))

    print(f"\nstate before unwind: {state}")
    s.unwind()
    print(f"state after  unwind: {state}\n")


def demo_semantic_shadow() -> None:
    print("═" * 60)
    print("MODEL B — semantic shadow")
    print("═" * 60)
    s = ConjugateStack(max_depth=8)

    s.push("search",  {"query": "moon eclipse"},
           label="astronomy alignment",
           alts=["resonance", "coincidence"],
           energy=0.8)
    s.push("reflect", {"topic": "glimmer"},
           label="poetic interpretation",
           alts=["spiritual", "mathematical"],
           energy=0.6)

    print()
    s.describe()
    print()


def demo_overflow() -> None:
    print("═" * 60)
    print("MODEL C — overflow to conjugate (no crash)")
    print("═" * 60)
    s = ConjugateStack(max_depth=3)

    for i, letter in enumerate(["A", "B", "C", "D", "E", "F"]):
        s.push(letter, label=f"node-{letter}", energy=round(1.0 - i * 0.15, 2))

    print()
    s.describe()
    print()
    s.unwind()
    restored = s.reintegrate()
    print(f"\nrestored from conjugate: {[c.name for c in restored]}")


def demo_recursive_descent() -> None:
    """
    Fibonacci via explicit conjugate stack.
    When depth would overflow, the frame is compressed instead of crashing.
    The tree still produces a value via the conjugate memo.
    """
    print("═" * 60)
    print("MODEL C extended — recursive descent with conjugate fallback")
    print("═" * 60)

    cs = ConjugateStack(max_depth=5, verbose=False)
    memo: dict[int, int] = {}

    def fib(n: int) -> int:
        if n in memo:
            return memo[n]
        if n <= 1:
            return n

        with cs.frame(f"fib({n})", {"n": n}, label="fibonacci", energy=1 / n) as cf:
            if cf.overflowed:
                # conjugate fallback: approximate via golden ratio
                phi = (1 + 5 ** 0.5) / 2
                approx = round(phi ** n / 5 ** 0.5)
                memo[n] = approx
                return approx
            result = fib(n - 1) + fib(n - 2)
            memo[n] = result
            return result

    print(f"{'n':>4}  {'fib(n)':>8}")
    for i in range(12):
        print(f"{i:>4}  {fib(i):>8}")
    print(f"\nstack state after all calls: {cs!r}\n")


if __name__ == "__main__":
    demo_return_trace()
    print()
    demo_semantic_shadow()
    print()
    demo_overflow()
    print()
    demo_recursive_descent()
