#!/usr/bin/env python
"""codec.py — Pascal lifting codec + Markov/Haar/CF codec

Two complementary structural encoders sharing the same mathematical
foundation: binomial stencils, finite-difference equivalence, and MDL cost.

Pascal lifting (default CLI)
    Reads a file, computes per-line multilevel lifting coefficients using
    stencils selected by a Pascal(mod 8) phase variable, encodes everything as
    a compact integer, and reconstructs the file exactly.

Markov + Haar + CF  (compress / decompress subcommands)
    Predicts bytes with a Markov model, computes residuals, applies a
    multi-level Haar wavelet transform, thresholds small coefficients, and
    represents the survivors as continued fractions.  Non-zero coefficients
    are stored as adaptive-depth continued fractions (depth ∝ log_φ |c|).

    File-level SVD (svd-compress subcommand) first decorrelates lines via a
    masked low-rank factorisation (conjugate-geometry: padding excluded from
    the basis), then Haar+CF-encodes only the per-line residuals.

Usage
    python codec.py                        # lift self, print programs + coeffs
    python codec.py --input file.txt -o c.json
    python codec.py reconstruct c.json -o out.bin
    python codec.py compress  "hello world"
    python codec.py compress  --file file.txt
    python codec.py svd-compress file.py --rank 16 --threshold 0.5
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import typer

app = typer.Typer(
    add_completion=False,
    help="Pascal(mod 8) lifting + Markov/Haar/CF codec.",
)

FORMAT_VERSION = "tang-lift-pascal8-v1"
GENOME_SEED    = 0
CARRY_POLICY   = 0  # 0 = lossless (placeholder for future truncation)


# ── exceptions ────────────────────────────────────────────────────────────────

class CapsidProgramError(ValueError):
    pass


# ── math primitives ───────────────────────────────────────────────────────────

def binom(n: int, k: int) -> int:
    """Binomial coefficient C(n, k)."""
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)
    c = 1
    for i in range(1, k + 1):
        c = (c * (n - k + i)) // i
    return int(c)


def binom_mod8(n: int, k: int) -> int:
    """C(n, k) mod 8 — the Pascal(mod 8) field selector."""
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)
    c = 1
    for i in range(1, k + 1):
        c = (c * (n - k + i)) // i
    return int(c % 8)


def pascal_row(n: int, mod: Optional[int] = None) -> List[int]:
    """Row n of Pascal's triangle, optionally reduced mod m."""
    row = [binom(n, k) for k in range(n + 1)]
    if mod is None:
        return row
    m = int(mod)
    if m <= 0:
        raise ValueError("mod must be positive")
    return [int(x % m) for x in row]


def forward_difference_weights(order: int, mod: Optional[int] = None) -> List[int]:
    """Weights for the order-d forward-difference operator.

    Δ^d f(x) = Σ_{k=0}^{d} (−1)^{d−k} C(d,k) f(x+k)
    """
    d = int(order)
    if d < 0:
        raise ValueError("order must be nonneg")
    weights = [((-1) ** (d - k)) * binom(d, k) for k in range(d + 1)]
    if mod is None:
        return [int(w) for w in weights]
    m = int(mod)
    if m <= 0:
        raise ValueError("mod must be positive")
    return [int(w % m) for w in weights]


def carry_count_base_p(n: int, k: int, p: int) -> int:
    """Carries when adding k and (n−k) in base p.

    By Kummer's theorem equals v_p(C(n,k)) for prime p.
    """
    base = int(p)
    if base <= 1:
        raise ValueError("base must be >= 2")
    if k < 0 or k > n:
        return 0
    a, b = int(k), int(n - k)
    carries = carry = 0
    while a > 0 or b > 0 or carry:
        if a % base + b % base + carry >= base:
            carries += 1
            carry = 1
        else:
            carry = 0
        a //= base
        b //= base
    return carries


def finite_difference_derivative(f, x0: float, h: float, order: int) -> float:
    """Forward-difference approximation of f^(order)(x0)."""
    d = int(order)
    if d < 0:
        raise ValueError("order must be nonneg")
    if h == 0.0:
        raise ValueError("h must be nonzero")
    weights = forward_difference_weights(d)
    s = sum(float(w) * float(f(x0 + k * h)) for k, w in enumerate(weights))
    return s / (h ** d if d else 1.0)


def cyclic_distance_mod8(a: int, b: int) -> int:
    da = (int(a) - int(b)) & 7
    db = (int(b) - int(a)) & 7
    return int(min(da, db))


# ── signal utilities ──────────────────────────────────────────────────────────

def next_pow2(n: int) -> int:
    """Smallest power of 2 that is >= n."""
    if n <= 1:
        return 1
    return 1 << ((n - 1).bit_length())


def shift_round(x: int, bits: int) -> int:
    """Symmetric rounding for division by 2**bits (integer, no floats)."""
    if bits <= 0:
        return int(x)
    sign = -1 if x < 0 else 1
    ax = -x if x < 0 else x
    return sign * int((ax + (1 << (bits - 1))) >> bits)


def reflect_index(i: int, n: int) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        else:
            i = 2 * n - i - 1
    return i


def get_reflect(arr: Sequence[int], i: int) -> int:
    return int(arr[reflect_index(i, len(arr))])


def pad_reflect(values: Sequence[int], target_len: int) -> List[int]:
    base = [int(x) for x in values]
    n = len(base)
    if n == 0:
        return []
    if target_len < n:
        raise ValueError("target_len must be >= len(values)")
    out = list(base)
    for i in range(n, target_len):
        out.append(base[reflect_index(i, n)])
    return out


def ring(i: int, *arr) -> object:
    """Cyclic array indexing."""
    return arr[i % len(arr)]


def rawdiff(line: str) -> List[int]:
    """First-order difference of character ordinals."""
    ords0 = [0] + [ord(c) for c in line]
    return [ords0[i] - ords0[i - 1] for i in range(1, len(ords0))]


def chrprint(c: float) -> str:
    """Render a float as a printable ASCII character."""
    rc = round(c)
    if 32 <= rc <= 126:
        return chr(rc)
    return '.' if rc < 32 else '~'


# ── Pascal lifting stencils ───────────────────────────────────────────────────

def stencils_for_residue(r: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """(predict(a, b, shift), update(c, d, shift)) for residue class r mod 8."""
    table: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
        0: ((1,  1, 1), (1,  1, 2)),
        1: ((1,  0, 1), (1,  0, 1)),
        2: ((1, -1, 1), (1,  1, 1)),
        3: ((2, -1, 1), (1,  2, 1)),
        4: ((1,  1, 1), (1,  1, 1)),
        5: ((-1, 2, 1), (2,  1, 1)),
        6: ((-1, 1, 1), (1, -1, 1)),
        7: ((0,  1, 1), (0,  1, 1)),
    }
    return table[int(r) & 7]


# ── Pascal lifting codec ──────────────────────────────────────────────────────

def lift_forward(
    values: Sequence[int],
    seed: int,
    schedule: Sequence[Tuple[int, int, int]],
) -> Tuple[int, int, int, List[int]]:
    """Forward multilevel Pascal lifting.

    Returns (n_orig, n_pad, levels, coeff_stream).
    coeff_stream = [coarsest_approx..., detail_L-1..., ..., detail_0...]
    """
    n_orig = len(values)
    if n_orig == 0:
        return 0, 0, 0, []

    n_pad  = next_pow2(n_orig)
    work   = pad_reflect(values, n_pad)
    levels = n_pad.bit_length() - 1

    approx  = work
    details: List[List[int]] = []
    sched   = list(schedule)
    sched_i = 0

    def next_sel(fallback_level: int, fallback_i: int) -> int:
        nonlocal sched_i
        if sched:
            d, s, phi = sched[sched_i % len(sched)]
            sched_i += 1
            return (binom_mod8(seed + int(d), int(s)) + int(phi)) & 7
        return binom_mod8(seed + fallback_level + fallback_i + 1, fallback_level + 1) & 7

    for level in range(levels):
        even = approx[0::2]
        odd  = approx[1::2]

        for i in range(len(odd)):
            (a, b, sh_p), _ = stencils_for_residue(next_sel(level, i))
            pred   = shift_round(a * get_reflect(even, i) + b * get_reflect(even, i + 1), sh_p)
            odd[i] = int(odd[i]) - pred

        for i in range(len(even)):
            _, (c, d, sh_u) = stencils_for_residue(next_sel(level, i))
            upd     = shift_round(c * (get_reflect(odd, i - 1) if odd else 0)
                                 + d * (get_reflect(odd, i)     if odd else 0), sh_u)
            even[i] = int(even[i]) + upd

        details.append(odd)
        approx = even

    stream: List[int] = [int(x) for x in approx]
    for level in reversed(range(levels)):
        stream.extend(int(x) for x in details[level])
    return n_orig, n_pad, levels, stream


def lift_inverse(
    n_orig: int,
    n_pad:  int,
    levels: int,
    stream: Sequence[int],
    seed:   int,
    schedule: Sequence[Tuple[int, int, int]],
) -> List[int]:
    """Inverse multilevel Pascal lifting — perfect reconstruction."""
    if n_orig == 0:
        return []
    if n_pad <= 0 or (n_pad & (n_pad - 1)) != 0:
        raise ValueError("n_pad must be a power of two")
    if levels != n_pad.bit_length() - 1:
        raise ValueError("levels does not match n_pad")

    approx_len = n_pad >> levels
    approx     = [int(x) for x in stream[:approx_len]]
    idx        = approx_len

    details: List[List[int]] = []
    for level in reversed(range(levels)):
        dlen = n_pad >> (level + 1)
        details.append([int(x) for x in stream[idx:idx + dlen]])
        idx += dlen

    sched   = list(schedule)
    sched_i = 0

    def next_sel(fallback_level: int, fallback_i: int) -> int:
        nonlocal sched_i
        if sched:
            d, s, phi = sched[sched_i % len(sched)]
            sched_i += 1
            return (binom_mod8(seed + int(d), int(s)) + int(phi)) & 7
        return binom_mod8(seed + fallback_level + fallback_i + 1, fallback_level + 1) & 7

    for inv_level, odd in enumerate(details):
        level = levels - 1 - inv_level
        even  = approx

        for i in range(len(even)):
            _, (c, d, sh_u) = stencils_for_residue(next_sel(level, i))
            upd     = shift_round(c * (get_reflect(odd, i - 1) if odd else 0)
                                 + d * (get_reflect(odd, i)     if odd else 0), sh_u)
            even[i] = int(even[i]) - upd

        for i in range(len(odd)):
            (a, b, sh_p), _ = stencils_for_residue(next_sel(level, i))
            pred   = shift_round(a * get_reflect(even, i) + b * get_reflect(even, i + 1), sh_p)
            odd[i] = int(odd[i]) + pred

        merged: List[int] = []
        for i in range(len(even)):
            merged.append(int(even[i]))
            if i < len(odd):
                merged.append(int(odd[i]))
        approx = merged

    return approx[:n_orig]


# ── capsid VM ─────────────────────────────────────────────────────────────────

def tokenize(program: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    while i < len(program):
        ch = program[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit():
            j = i + 1
            while j < len(program) and program[j].isdigit():
                j += 1
            tokens.append(program[i:j])
            i = j
            continue
        if ch in "+-*/^%()":
            tokens.append(ch)
            i += 1
            continue
        raise CapsidProgramError(f"unexpected character: {ch!r}")
    return tokens


def parse_expr(
    tokens:        Sequence[str],
    pos:           int,
    depth_stack:   List[int],
    current_depth: int,
    *,
    allow_arith: bool = False,
) -> Tuple[int, int]:
    def parse_primary(p: int) -> Tuple[int, int]:
        if p >= len(tokens):
            raise CapsidProgramError("unexpected end of expression")
        t = tokens[p]
        if t == "(":
            v, p2 = parse_expr(tokens, p + 1, depth_stack, current_depth, allow_arith=True)
            if p2 >= len(tokens) or tokens[p2] != ")":
                raise CapsidProgramError("missing ')' in expression")
            return v, p2 + 1
        if t == "/":
            return int(depth_stack[-1] if depth_stack else current_depth), p + 1
        if t == "+":
            v, p2 = parse_primary(p + 1); return int(v), p2
        if t == "-":
            v, p2 = parse_primary(p + 1); return -int(v), p2
        if t.isdigit():
            return int(t), p + 1
        raise CapsidProgramError(f"unexpected token: {t!r}")

    def prec(op: str) -> int:
        return {'^': 3, '*': 2, '%': 2, '+': 1, '-': 1}.get(op, 0)

    def apply(a: int, op: str, b: int) -> int:
        if op == '+': return a + b
        if op == '-': return a - b
        if op == '*': return a * b
        if op == '%':
            if b == 0: raise CapsidProgramError("mod by zero")
            return a % b
        if op == '^':
            if b < 0: raise CapsidProgramError("negative exponent")
            return pow(a, b)
        raise CapsidProgramError(f"unknown op: {op!r}")

    lhs, pos = parse_primary(pos)
    if not allow_arith:
        return int(lhs), pos

    def parse_rhs(min_p: int, lhs_v: int, p: int) -> Tuple[int, int]:
        while p < len(tokens):
            op = tokens[p]
            if op not in ('+', '-', '*', '%', '^'):
                break
            if prec(op) < min_p:
                break
            next_min = prec(op) + (0 if op == '^' else 1)
            rhs, p2 = parse_primary(p + 1)
            rhs, p3 = parse_rhs(next_min, rhs, p2)
            lhs_v = apply(lhs_v, op, rhs)
            p = p3
        return lhs_v, p

    return parse_rhs(1, lhs, pos)


def execute_program(program: str) -> List[Tuple[int, int, int]]:
    """Execute a capsid-VM program string; return [(d, s, phi), ...]."""
    program = program.strip()
    if not program:
        return []

    tokens      = tokenize(program)
    depth_stack: List[int] = []
    d = s = phi = 0
    emitted: List[Tuple[int, int, int]] = []

    def exec_block(p: int) -> int:
        nonlocal d, s, phi
        while p < len(tokens):
            t = tokens[p]
            if t == ")":
                return p
            if t == "/":
                depth_stack.append(d); p += 1; continue

            val, p2 = parse_expr(tokens, p, depth_stack, d)
            if p2 >= len(tokens):
                raise CapsidProgramError("expected opcode after expression")
            op = tokens[p2]

            if op == "*":
                if p2 + 1 >= len(tokens) or tokens[p2 + 1] != "(":
                    raise CapsidProgramError("expected '(' after '*'")
                reps = int(val)
                if reps < 0: raise CapsidProgramError("repeat must be >= 0")
                block_end = exec_block(p2 + 2)
                if block_end >= len(tokens) or tokens[block_end] != ")":
                    raise CapsidProgramError("missing ')' after repeat block")
                for _ in range(reps):
                    exec_block(p2 + 2)
                p = block_end + 1; continue

            if op == "+":
                for _ in range(int(val)):
                    d += 1; s += 1; emitted.append((d, s, phi))
                p = p2 + 1; continue

            if op == "-":
                for _ in range(int(val)):
                    d += 1; emitted.append((d, s, phi))
                p = p2 + 1; continue

            if op == "%":
                phi = (phi + int(val)) & 7
                p = p2 + 1; continue

            if op == "^":
                p = p2 + 1; continue  # carry policy, reserved

            raise CapsidProgramError(f"unexpected opcode: {op!r}")
        return p

    pos = exec_block(0)
    if pos != len(tokens):
        raise CapsidProgramError("unexpected trailing tokens")
    return emitted


def construct_program_for_line(line: bytes, line_index: int) -> str:
    """Derive a compact capsid-VM program from the byte parity pattern of a line."""
    b = list(line)
    if not b:
        return f"{line_index & 7}% 1-"

    parts = [f"{line_index & 7}%"]
    i = 0
    while i < len(b):
        first  = b[i]
        parity = first & 1
        op     = "+" if parity else "-"
        run    = 1
        i += 1
        while i < len(b) and ((b[i] & 1) == parity):
            run += 1; i += 1
        parts.append(f"{first & 7}%")
        parts.append(f"{run}{op}")
    return " ".join(parts)


def schedule_len_for_line(line: bytes) -> int:
    """Total selector calls in lift_forward for this line."""
    n = len(line)
    if n <= 0:
        return 0
    return max(0, (2 * next_pow2(n)) - 2)


# ── DP schedule solver ────────────────────────────────────────────────────────

def solve_program_dp_proxy(
    line:          bytes,
    *,
    seed:          int,
    line_index:    int,
    schedule_len:  int,
    w_fit:         float = 1.0,
    w_phi:         float = 0.15,
    w_switch:      float = 0.08,
    w_prog:        float = 0.02,
    max_len:       int   = 2048,
) -> str:
    """Minimum-cost lifting schedule via DP on the (d, k, φ) Pascal lattice.

    Cost per step:
        c = w_fit·R + w_φ·𝟙[Δφ≠0] + w_s·𝟙[op changed] + w_p
    where R = ⌈log₂(|residual|+1)⌉ under the chosen binomial stencil.
    """
    schedule_len = min(int(schedule_len), int(max_len)) if max_len > 0 else int(schedule_len)
    if schedule_len <= 0:
        return ""

    samples = list(line) if line else [line_index & 0xFF]
    n_orig  = len(samples) or 1
    n_pad   = next_pow2(n_orig)
    work    = pad_reflect(samples, n_pad)
    levels  = n_pad.bit_length() - 1
    max_calls = max(0, 2 * n_pad - 2)
    schedule_len = min(schedule_len, max_calls) if max_calls else 0
    if schedule_len <= 0:
        return ""

    fit_costs: List[List[int]] = [[0] * 8 for _ in range(schedule_len)]
    approx = work
    tick   = 0
    for _level in range(levels):
        n    = len(approx)
        half = n // 2
        even = approx[0::2]
        odd  = approx[1::2]
        for i in range(half):
            if tick >= schedule_len:
                break
            for sel in range(8):
                (a, b, sh_p), _ = stencils_for_residue(sel)
                pred = shift_round(a * get_reflect(even, i) + b * get_reflect(even, i + 1), sh_p)
                residual = int(get_reflect(odd, i)) - int(pred)
                fit_costs[tick][sel] = (abs(residual) + 1).bit_length()
            tick += 1
        for _ in range(half):
            if tick >= schedule_len:
                break
            tick += 1
        approx = even
        if tick >= schedule_len:
            break

    INF = 1e30
    dp: List[List[List[List[float]]]] = [
        [[[INF] * 3 for _ in range(8)] for _ in range(schedule_len + 1)]
        for _ in range(schedule_len + 1)
    ]
    back: Dict[Tuple[int, int, int, int], Tuple[int, int, int, int, int, str]] = {}

    start_phi = int(line_index) & 7
    dp[0][0][start_phi][0] = 0.0

    for t in range(schedule_len):
        for k in range(t + 1):
            for phi in range(8):
                for last_op in range(3):
                    base = dp[t][k][phi][last_op]
                    if base >= INF:
                        continue
                    for op in ("+", "-"):
                        k2       = k + (1 if op == "+" else 0)
                        last_op2 = 1 if op == "+" else 2
                        switch   = 1.0 if last_op in (1, 2) and last_op != last_op2 else 0.0
                        for dphi in range(8):
                            phi2  = (phi + dphi) & 7
                            d2    = t + 1
                            sel   = (binom_mod8(seed + d2, k2) + phi2) & 7
                            cost  = (base
                                     + w_fit    * fit_costs[t][sel]
                                     + w_phi    * (1.0 if dphi else 0.0)
                                     + w_switch * switch
                                     + w_prog)
                            if cost < dp[d2][k2][phi2][last_op2]:
                                dp[d2][k2][phi2][last_op2] = cost
                                back[(d2, k2, phi2, last_op2)] = (t, k, phi, last_op, dphi, op)

    best_cost = INF
    best_state: Optional[Tuple[int, int, int, int]] = None
    for k in range(schedule_len + 1):
        for phi in range(8):
            for lo in range(3):
                c = dp[schedule_len][k][phi][lo]
                if c < best_cost:
                    best_cost  = c
                    best_state = (schedule_len, k, phi, lo)

    if best_state is None:
        return ""

    steps: List[Tuple[int, str]] = []
    cur = best_state
    while cur[0] > 0:
        prev = back[cur]
        steps.append((int(prev[4]), str(prev[5])))
        cur = (prev[0], prev[1], prev[2], prev[3])
    steps.reverse()

    parts = [f"{start_phi}%"]
    for dphi, op in steps:
        if dphi:
            parts.append(f"{dphi}%")
        parts.append(f"1{op}")

    # Merge consecutive same-op runs
    compact: List[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok.endswith("%"):
            compact.append(tok); i += 1; continue
        if tok[-1] in "+-" and tok[:-1].isdigit():
            op    = tok[-1]
            total = int(tok[:-1])
            j     = i + 1
            while j < len(parts) and parts[j][-1] == op and parts[j][:-1].isdigit() and not parts[j].endswith("%"):
                total += int(parts[j][:-1]); j += 1
            compact.append(f"{total}{op}"); i = j; continue
        compact.append(tok); i += 1
    return " ".join(compact)


# ── Markov model ──────────────────────────────────────────────────────────────

def build_markov_model(text: str, order: int = 2) -> dict:
    """Order-m Markov transition counts over character ordinals."""
    model: dict = {}
    for i in range(len(text) - order):
        ctx  = tuple(ord(text[j]) for j in range(i, i + order))
        nxt  = ord(text[i + order])
        model.setdefault(ctx, {})[nxt] = model.get(ctx, {}).get(nxt, 0) + 1
    return model


def predict_next(model: dict, context: tuple) -> int:
    """Most likely next byte under the Markov model, or 0."""
    if context in model and model[context]:
        return max(model[context], key=model[context].get)
    return 0


def compute_residuals(text: str, model: dict, order: int = 2) -> List[int]:
    """r_i = x_i − x̂_i  where x̂_i is the Markov prediction."""
    residuals: List[int] = []
    ctx = (0,) * order
    for i, ch in enumerate(text):
        actual    = ord(ch)
        predicted = predict_next(model, ctx)
        residuals.append(actual - predicted)
        if i + order < len(text):
            ctx = tuple(ord(text[j]) for j in range(i, i + order))
    return residuals


def reconstruct_from_residuals(residuals: List[int], model: dict, order: int = 2) -> str:
    """Invert compute_residuals: x_i = x̂_i + r_i."""
    text: List[str] = []
    ctx = (0,) * order
    for residual in residuals:
        actual = max(0, min(255, predict_next(model, ctx) + residual))
        text.append(chr(actual))
        if len(text) >= order:
            ctx = tuple(ord(text[-j]) for j in range(order, 0, -1))
    return "".join(text)


# ── Haar wavelet ──────────────────────────────────────────────────────────────

def haar_wavelet_transform(signal: List[float]) -> Tuple[List[float], List[float]]:
    """Single-level Haar: a_i = (s_{2i}+s_{2i+1})/2, d_i = (s_{2i}−s_{2i+1})/2."""
    averages, details = [], []
    for i in range(0, len(signal), 2):
        averages.append((signal[i] + signal[i + 1]) / 2)
        details.append( (signal[i] - signal[i + 1]) / 2)
    return averages, details


def multi_level_haar(signal: List[float], levels: int) -> List[List[float]]:
    """Multi-level Haar transform; pads to next power of 2."""
    n_pad  = next_pow2(len(signal))
    signal = signal + [signal[-1]] * (n_pad - len(signal))
    coeffs, current = [], signal
    for _ in range(levels):
        if len(current) < 2:
            break
        avg, det = haar_wavelet_transform(current)
        coeffs.append(det)
        current = avg
    coeffs.append(current)
    coeffs.reverse()   # coarsest first
    return coeffs


def inverse_haar_wavelet(averages: List[float], details: List[float]) -> List[float]:
    """Inverse single-level Haar: s_{2i} = a_i+d_i, s_{2i+1} = a_i−d_i."""
    signal = []
    for a, d in zip(averages, details):
        signal.append(a + d)
        signal.append(a - d)
    return signal


def inverse_multi_level_haar(coeffs: List[List[float]]) -> List[float]:
    """Invert multi_level_haar: reconstruct from coarsest averages."""
    signal = coeffs[0]
    for level in range(1, len(coeffs)):
        signal = inverse_haar_wavelet(signal, coeffs[level])
    return signal


def threshold_coeffs(coeffs: List[List[float]], threshold: float) -> List[List[float]]:
    """Zero coefficients below threshold (lossy step)."""
    return [[c if abs(c) >= threshold else 0.0 for c in level] for level in coeffs]


# ── continued fractions ───────────────────────────────────────────────────────

def continued_fraction(x: float, max_depth: int = 10) -> List[int]:
    """Partial continued fraction: x = a₀ + 1/(a₁ + 1/(a₂ + …))"""
    if x == 0:
        return [0]
    cf = []
    for _ in range(max_depth):
        a = math.floor(x)
        cf.append(a)
        frac = x - a
        if frac == 0:
            break
        x = 1 / frac
    return cf


def continued_fraction_to_float(cf: List[int]) -> float:
    """Reconstruct float from partial continued fraction."""
    if not cf:
        return 0.0
    result = float(cf[-1])
    for a in reversed(cf[:-1]):
        result = a + 1 / result
    return result


_LOG_PHI = math.log((1.0 + math.sqrt(5.0)) / 2.0)   # ln(φ) ≈ 0.4812


def _cf_depth_for(c: float) -> int:
    """Principled adaptive CF depth from approximation theory.

    The number of CF partial quotients needed to represent a value x with
    bounded relative error is O(log_φ(x)) where φ is the golden ratio.
    This gives a natural per-coefficient depth budget:
      depth(c) = max(1, ⌊log_φ(1+|c|)⌋ + 1)

    Results for typical Haar residuals (−128…128):
      |c| = 0.1 → depth 1    |c| = 1  → depth 2
      |c| = 5   → depth 4    |c| = 20 → depth 7
      |c| = 128 → depth 10   vs fixed depth=5 for all
    """
    return max(1, int(math.log1p(abs(c)) / _LOG_PHI) + 1)


def sparsify_with_cf(
    coeffs:   List[List[float]],
    cf_depth: int = 5,
    adaptive: bool = True,
) -> List[List[Tuple[int, List[int]]]]:
    """Encode non-zero coefficients as (sign, cf) pairs; zeros as (0, []).

    adaptive=True (default): each coefficient's CF depth is set by
    depth(c) = max(1, ⌊log_φ(1+|c|)⌋+1) — small residuals use fewer terms,
    large residuals use more.  cf_depth is capped at (floor + cf_depth) so
    the caller can still bound the maximum.

    adaptive=False: every non-zero coefficient gets exactly cf_depth terms.
    """
    sparse_cf = []
    for level in coeffs:
        level_cf = []
        for c in level:
            if c == 0:
                level_cf.append((0, []))
            else:
                sign  = 1 if c >= 0 else -1
                depth = min(_cf_depth_for(c), cf_depth) if adaptive else cf_depth
                level_cf.append((sign, continued_fraction(abs(c), depth)))
        sparse_cf.append(level_cf)
    return sparse_cf


def reconstruct_from_cf(
    sparse_cf: List[List[Tuple[int, List[int]]]],
) -> List[List[float]]:
    """Reconstruct float coefficients from sparse (sign, cf) representation."""
    return [
        [0.0 if sign == 0 else sign * continued_fraction_to_float(cf)
         for sign, cf in level]
        for level in sparse_cf
    ]


# ── Markov + Haar + CF codec ──────────────────────────────────────────────────

@dataclass
class SparseCompressed:
    """Result of compress_string: original text, compressed data, reconstruction."""
    original:        str
    compressed_data: dict
    reconstructed:   str

    @property
    def sparsity_ratio(self) -> float:
        total   = sum(len(lv) for lv in self.compressed_data["sparse_cf"])
        nonzero = sum(1 for lv in self.compressed_data["sparse_cf"]
                      for sign, _ in lv if sign != 0)
        return nonzero / total if total > 0 else 0

    @property
    def compression_info(self) -> str:
        total   = sum(len(lv) for lv in self.compressed_data["sparse_cf"])
        nonzero = sum(1 for lv in self.compressed_data["sparse_cf"]
                      for sign, _ in lv if sign != 0)
        orig    = self.compressed_data["original_length"]
        return (f"len={orig}, coeffs={total}, nonzero={nonzero}, "
                f"sparsity={1 - self.sparsity_ratio:.1%}")

    def __str__(self) -> str:
        return (f"original: {self.original!r} → "
                f"{self.compression_info} → "
                f"reconstructed: {self.reconstructed!r}")


def compress_string(
    s:            str,
    levels:       int   = 3,
    threshold:    float = 1.0,
    cf_depth:     int   = 5,
    markov_order: int   = 1,
    adaptive_cf:  bool  = True,
) -> dict:
    """Compress a string: Markov residuals → Haar wavelets → continued fractions.

    adaptive_cf=True (default): CF depth scales with coefficient magnitude so
    large coefficients are encoded with higher precision at no cost to small ones.
    """
    if not s:
        return {
            "original_length": 0, "markov_order": markov_order,
            "markov_model": {}, "levels": levels, "threshold": threshold,
            "cf_depth": cf_depth, "adaptive_cf": adaptive_cf, "sparse_cf": [],
        }
    model     = build_markov_model(s, markov_order)
    residuals = compute_residuals(s, model, markov_order)
    coeffs    = multi_level_haar([float(r) for r in residuals], levels)
    sparse    = threshold_coeffs(coeffs, threshold)
    return {
        "original_length": len(s),
        "markov_order":    markov_order,
        "markov_model":    model,
        "levels":          levels,
        "threshold":       threshold,
        "cf_depth":        cf_depth,
        "adaptive_cf":     adaptive_cf,
        "sparse_cf":       sparsify_with_cf(sparse, cf_depth, adaptive=adaptive_cf),
    }


def decompress_string(compressed: dict) -> str:
    """Invert compress_string."""
    if compressed["original_length"] == 0:
        return ""
    model         = compressed["markov_model"]
    markov_order  = compressed["markov_order"]
    coeffs        = reconstruct_from_cf(compressed["sparse_cf"])
    residuals_f   = inverse_multi_level_haar(coeffs)
    residuals     = [int(round(r)) for r in residuals_f]
    text          = reconstruct_from_residuals(residuals, model, markov_order)
    return text[:compressed["original_length"]]


def compress_line(line: str) -> SparseCompressed:
    compressed = compress_string(line, threshold=0.0, cf_depth=20)
    return SparseCompressed(line, compressed, decompress_string(compressed))


# ── Embedding-based nearest-line predictor ────────────────────────────────────
#
# For multi-line input (e.g., source files), source code has massive cross-line
# redundancy: similar function signatures, repeated import patterns, indented
# closings.  The within-string Markov model is blind to this.
#
# Strategy: embed each line as a character n-gram feature vector (from
# stack_field.embed), find the most similar *previous* line, and predict the
# current line as a byte-delta from that reference.  Only the small residual
# is then passed to the Haar+CF codec.  If no good match exists (cosine below
# threshold) we fall back to pure Markov prediction.

def _embed_line(line: str) -> "np.ndarray":
    """Character bigram+trigram feature hash → L2-normalised float32 vector."""
    import hashlib, math
    import numpy as np
    DIM = 256
    vec = np.zeros(DIM, dtype=np.float32)
    text = line.lower()
    for n in (2, 3):
        for i in range(len(text) - n + 1):
            gram = text[i:i + n]
            h = int(hashlib.md5(gram.encode()).hexdigest(), 16) % DIM
            vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _cosine(a: "np.ndarray", b: "np.ndarray") -> float:
    import numpy as np
    dot = float(np.dot(a, b))
    return max(-1.0, min(1.0, dot))   # already L2-normalised


def compress_file_lines(
    lines:           List[str],
    embed_threshold: float = 0.70,
    **haar_kwargs,
) -> dict:
    """Compress a list of lines using embedding-based nearest-line prediction.

    For each line, we search the previous lines for the most similar one
    (cosine similarity of character n-gram embeddings).  If the best match
    exceeds *embed_threshold*, we store only the byte-level delta residual
    relative to that reference line — which is typically much smaller than
    the raw byte values.  Lines without a good match fall back to the
    standard Markov + Haar + CF codec.

    The compressed payload is a list of per-line records:
      {"kind": "delta",  "ref": <line index>, "residual": <compress_string(…)>}
      {"kind": "markov", "data": <compress_string(…)>}

    Returns a dict that can be passed to decompress_file_lines().
    """
    import numpy as np

    embeddings: List[np.ndarray] = []
    records:    List[dict]       = []

    for i, line in enumerate(lines):
        emb = _embed_line(line)

        best_score, best_j = -1.0, -1
        for j, prev_emb in enumerate(embeddings):
            score = _cosine(emb, prev_emb)
            if score > best_score:
                best_score, best_j = score, j

        if best_score >= embed_threshold and best_j >= 0:
            ref_line = lines[best_j]
            # Byte-delta residual (mod 256 so values stay in −127…128)
            n   = max(len(line), len(ref_line))
            a   = [ord(c) for c in line.ljust(n)]
            b   = [ord(c) for c in ref_line.ljust(n)]
            delta_str = "".join(chr((x - y) % 256) for x, y in zip(a, b))
            records.append({
                "kind":     "delta",
                "ref":      best_j,
                "score":    round(best_score, 4),
                "orig_len": len(line),
                "residual": compress_string(delta_str, **haar_kwargs),
            })
        else:
            records.append({
                "kind": "markov",
                "data": compress_string(line, **haar_kwargs),
            })

        embeddings.append(emb)

    delta_count  = sum(1 for r in records if r["kind"] == "delta")
    markov_count = len(records) - delta_count
    return {
        "lines":         lines,
        "embed_threshold": embed_threshold,
        "records":       records,
        "delta_count":   delta_count,
        "markov_count":  markov_count,
    }


def decompress_file_lines(compressed: dict) -> List[str]:
    """Invert compress_file_lines: reconstruct each line from its record."""
    records    = compressed["records"]
    orig_lines = compressed["lines"]
    result: List[str] = []

    for i, rec in enumerate(records):
        if rec["kind"] == "markov":
            result.append(decompress_string(rec["data"]))
        else:
            ref_line  = result[rec["ref"]]
            delta_str = decompress_string(rec["residual"])
            n         = max(len(ref_line), len(delta_str))
            ref_pad   = ref_line.ljust(n)
            reconstructed = "".join(
                chr((ord(r) + ord(d)) % 256)
                for r, d in zip(ref_pad, delta_str)
            )
            result.append(reconstructed[:rec["orig_len"]])

    return result






# ── Tensor utilities (file → ordinal tensor) ─────────────────────────────────
#
# Reads a text file as a (lines × max_cols) torch tensor of character ordinals.
# The same conjugate-geometry masking used in compress_file_svd applies here:
# zero-padding at line ends is conjugate, not data.

def file_to_tensor(path: "Optional[Path]" = None) -> "torch.Tensor":
    """Load a text file as a float32 ordinal tensor of shape (lines, max_cols).

    Zero-padding at line ends is conjugate geometry — use the active mask
    (W[i,j] = 1 if j < len(line_i)) to exclude it from any computation.

    Requires torch; falls back gracefully when not available.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("file_to_tensor requires torch") from exc

    src   = path or Path(__file__).resolve()
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    maxlen = max(len(l) for l in lines) if lines else 0
    padded = [
        [ord(c) for c in line] + [0] * (maxlen - len(line))
        for line in lines
    ]
    return torch.tensor(padded, dtype=torch.float32)


def file_to_mask(path: "Optional[Path]" = None) -> "torch.Tensor":
    """Return boolean active-position mask W of shape (lines, max_cols).

    W[i, j] = True  iff position j holds an actual character in line i.
    W[i, j] = False for conjugate (padding) positions.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("file_to_mask requires torch") from exc

    src   = path or Path(__file__).resolve()
    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    maxlen = max(len(l) for l in lines) if lines else 0
    mask = [
        [j < len(line) for j in range(maxlen)]
        for line in lines
    ]
    return torch.tensor(mask, dtype=torch.bool)

# ── SVD global decorrelation (conjugate geometry) ─────────────────────────────
#
# Padding positions (j ≥ len(line_i)) are geometrically absent — they live in
# the *conjugate* space and must not bias the SVD basis.  The active geometry
# is only the rectangle of actual character positions.
#
# Algorithm (weighted / masked centring):
#   1. col_mean[j] = mean over rows where position j is an actual char
#      (padding rows excluded from the average — they are in the conjugate)
#   2. M_centred = M − col_mean, then M_centred[i, len(line_i):] = 0
#      (conjugate collapse: padding exits active geometry, contributes 0 to SVD)
#   3. Rank-k SVD of the masked centred matrix M̃
#   4. Haar+CF encode only the residual within each line's actual length
#
# Decompression "reintegrates" padding from the conjugate (line lengths stored)
# — no prediction needed for the conjugate positions.

def compress_file_svd(
    lines:        "List[str]",
    rank:         int   = 16,
    **haar_kwargs,
) -> dict:
    """Compress a file via conjugate-geometry masked SVD + Haar/CF residual coding.

    Padding is treated as conjugate space: it is excluded from column means and
    zeroed in the centred matrix before SVD, so the basis captures only genuine
    character structure.  Reports CF-term reduction vs naïve per-line Haar+CF.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("compress_file_svd requires numpy") from exc

    if not lines:
        return {"lines": [], "rank": rank, "shape": [0, 0],
                "col_mean": [], "U": [], "S": [], "Vt": [], "residuals": [],
                "haar_cf_terms_raw": 0, "haar_cf_terms_svd": 0,
                "cf_term_reduction": 0.0}

    L = len(lines)
    C = max(len(l) for l in lines)
    M = np.zeros((L, C), dtype=np.float64)
    W = np.zeros((L, C), dtype=np.float64)     # active-position mask
    for i, line in enumerate(lines):
        for j, ch in enumerate(line):
            M[i, j] = ord(ch)
            W[i, j] = 1.0

    # Column means over active positions only (conjugate positions excluded)
    col_count = W.sum(axis=0)                          # number of active rows per col
    col_mean  = np.where(col_count > 0,
                         M.sum(axis=0) / np.maximum(col_count, 1),
                         0.0)

    # Centre and then zero out conjugate (padding) positions
    M_centred = (M - col_mean) * W                     # conjugate collapse

    k        = min(rank, L, C)
    U, s, Vt = np.linalg.svd(M_centred, full_matrices=False)
    U_k      = U[:, :k]
    s_k      = s[:k]
    Vt_k     = Vt[:k, :]
    M_approx  = (U_k * s_k) @ Vt_k                    # centred approx, active geometry

    def count_cf_terms(d):
        return sum(len(cf) for lv in d["sparse_cf"] for sign, cf in lv if sign != 0)

    haar_cf_raw   = 0
    haar_cf_svd   = 0
    residual_rows = []

    for i in range(L):
        n = len(lines[i])
        if n == 0:
            haar_cf_raw += 0
            residual_rows.append(compress_string("", **haar_kwargs))
            continue

        # Baseline: Haar+CF on raw ordinal string
        haar_cf_raw += count_cf_terms(compress_string(lines[i], **haar_kwargs))

        # Residual in active geometry only (clipped to line length)
        resid_f = M_centred[i, :n] - M_approx[i, :n]
        # Zigzag-encode signed residuals → non-negative char ordinals
        resid_str = "".join(
            chr(v * 2 if v >= 0 else (-v) * 2 - 1)
            for v in (int(round(x)) for x in resid_f)
        )
        compressed_resid  = compress_string(resid_str, **haar_kwargs)
        haar_cf_svd      += count_cf_terms(compressed_resid)
        residual_rows.append(compressed_resid)

    reduction = round(1.0 - haar_cf_svd / max(1, haar_cf_raw), 4)
    return {
        "lines":             lines,
        "rank":              k,
        "shape":             [L, C],
        "col_mean":          col_mean.tolist(),
        "U":                 U_k.tolist(),
        "S":                 s_k.tolist(),
        "Vt":                Vt_k.tolist(),
        "residuals":         residual_rows,
        "haar_cf_terms_raw": haar_cf_raw,
        "haar_cf_terms_svd": haar_cf_svd,
        "cf_term_reduction": reduction,
    }


def decompress_file_svd(compressed: dict) -> "List[str]":
    """Invert compress_file_svd.

    For each line, reconstructs active positions from SVD basis + CF residual;
    conjugate positions (padding beyond line length) are reintegrated as empty
    — no prediction needed since line lengths are stored.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("decompress_file_svd requires numpy") from exc

    lines = compressed["lines"]
    if not lines:
        return []

    col_mean  = np.array(compressed["col_mean"], dtype=np.float64)
    k         = compressed["rank"]
    U_k       = np.array(compressed["U"],  dtype=np.float64)
    s_k       = np.array(compressed["S"],  dtype=np.float64)
    Vt_k      = np.array(compressed["Vt"], dtype=np.float64)
    M_approx  = (U_k * s_k) @ Vt_k          # centred approx

    result = []
    for i, rec in enumerate(compressed["residuals"]):
        n = len(lines[i])
        if n == 0:
            result.append("")
            continue
        resid_str  = decompress_string(rec)
        # Undo zigzag encoding
        resid_ints = [
            (ord(c) // 2) if (ord(c) % 2 == 0) else -((ord(c) + 1) // 2)
            for c in resid_str
        ]
        resid_row  = (resid_ints + [0] * n)[:n]
        # Reconstruct: add back column mean then add residual
        approx_row = (M_approx[i, :n] + col_mean[:n])
        reconstructed = [
            max(0, int(round(float(approx_row[j]) + resid_row[j])))
            for j in range(n)
        ]
        # Conjugate positions (j ≥ n) are reintegrated as absent — not stored
        result.append("".join(chr(min(v, 0x10FFFF)) for v in reconstructed))

    return result


def zigzag_encode(x: int) -> int:
    return x * 2 if x >= 0 else (-x) * 2 - 1

def zigzag_decode(u: int) -> int:
    return (u // 2) if (u % 2 == 0) else -((u + 1) // 2)

def encode_varint(u: int) -> bytes:
    if u < 0:
        raise ValueError("varint only supports nonneg")
    out = bytearray()
    while True:
        b = u & 0x7F; u >>= 7
        out.append(b | (0x80 if u else 0))
        if not u:
            break
    return bytes(out)

def decode_varint(data: bytes, start: int) -> Tuple[int, int]:
    shift = u = 0; i = start
    while True:
        if i >= len(data):
            raise ValueError("truncated varint")
        b = data[i]; i += 1
        u |= (b & 0x7F) << shift
        if not (b & 0x80):
            return u, i
        shift += 7
        if shift > 10_000:
            raise ValueError("varint too large")

def pack_line(
    seed: int, carry_policy: int, program: str,
    n_orig: int, n_pad: int, levels: int, coeffs: Sequence[int],
) -> int:
    buf = bytearray()
    for v in (seed, carry_policy):
        buf.extend(encode_varint(v))
    pb = program.encode("utf-8")
    buf.extend(encode_varint(len(pb))); buf.extend(pb)
    for v in (n_orig, n_pad, levels):
        buf.extend(encode_varint(v))
    for x in coeffs:
        buf.extend(encode_varint(zigzag_encode(int(x))))
    return int.from_bytes(b"\x01" + bytes(buf), "big")

def unpack_line(packed: int) -> Tuple[int, int, str, int, int, int, List[int]]:
    b = int(packed).to_bytes((int(packed).bit_length() + 7) // 8, "big")
    if not b or b[0] != 1:
        raise ValueError("invalid packed line")
    data = b[1:]; i = 0
    seed, i        = decode_varint(data, i)
    carry_pol, i   = decode_varint(data, i)
    prog_len, i    = decode_varint(data, i)
    program        = data[i:i + prog_len].decode("utf-8"); i += prog_len
    n_orig, i      = decode_varint(data, i)
    n_pad, i       = decode_varint(data, i)
    levels, i      = decode_varint(data, i)
    coeffs: List[int] = []
    for _ in range(n_pad):
        u, i = decode_varint(data, i)
        coeffs.append(zigzag_decode(u))
    if i != len(data):
        raise ValueError("extra data in packed line")
    return int(seed), int(carry_pol), program, int(n_orig), int(n_pad), int(levels), coeffs


# ── Binary serialization of Haar+CF codec output ─────────────────────────────────
#
# compress_string / compress_file_svd dicts are mapped to compact byte streams
# using LEB-128 varints, 2-bit sign packing, and raw float32 arrays for the
# SVD matrices.  This is the step that produces actual bytes-on-disk savings.
#
# Format A (single string):
#   flags(1) markov_order(1) levels(1) cf_depth(1)
#   original_length(varint) threshold_x1000(varint)
#   num_contexts(varint)  [context_bytes  num_trans(varint)
#                          [next_byte(1) count(varint)] ...]
#   num_levels(varint)
#     [num_coeffs(varint)  packed_signs(ceil(n/4) bytes)
#      for each non-zero: num_terms(varint) [term(varint) ...]]
#
# Format B (SVD file):
#   tag(1)=0x02  nrows(varint) ncols(varint) rank(varint)
#   col_mean(ncols*float32)  U(nrows*rank*float32)
#   S(rank*float32)  Vt(rank*ncols*float32)
#   for each row: line_len(varint) resid_blob_len(varint) resid_blob(bytes)

_SIGN_ZERO = 0
_SIGN_POS  = 1
_SIGN_NEG  = 2


def pack_compressed_string(d: dict) -> bytes:
    """Serialise a compress_string result dict to a compact byte string."""
    buf = bytearray()
    flags = 1 if d.get("adaptive_cf") else 0
    buf += bytes([flags, d["markov_order"], d["levels"], d["cf_depth"]])
    buf += encode_varint(d["original_length"])
    buf += encode_varint(int(round(d["threshold"] * 1000)))

    model = d["markov_model"]
    buf += encode_varint(len(model))
    for ctx, trans in model.items():
        for cp in ctx:                         # codepoints may exceed 255; use varint
            buf += encode_varint(cp)
        buf += encode_varint(len(trans))
        for nb, count in trans.items():
            buf += encode_varint(nb)           # next codepoint — also varint
            buf += encode_varint(count)

    sparse_cf = d["sparse_cf"]
    buf += encode_varint(len(sparse_cf))
    for level in sparse_cf:
        n = len(level)
        buf += encode_varint(n)
        # pack signs 4 per byte, 2 bits each: 0=zero 1=pos 2=neg
        sign_bytes = bytearray(math.ceil(n / 4))
        for idx, (sign, _) in enumerate(level):
            code = _SIGN_ZERO if sign == 0 else (_SIGN_POS if sign > 0 else _SIGN_NEG)
            sign_bytes[idx // 4] |= code << ((idx % 4) * 2)
        buf += bytes(sign_bytes)
        for sign, terms in level:
            if sign == 0:
                continue
            buf += encode_varint(len(terms))
            for t in terms:
                buf += encode_varint(t)
    return bytes(buf)


def unpack_compressed_string(data: bytes, start: int = 0):
    """Deserialise a pack_compressed_string blob; returns (dict, next_offset)."""
    i = start
    flags, markov_order, levels, cf_depth = data[i], data[i+1], data[i+2], data[i+3]
    i += 4
    adaptive_cf        = bool(flags & 1)
    original_length, i = decode_varint(data, i)
    thr_x1000, i       = decode_varint(data, i)
    threshold          = thr_x1000 / 1000.0

    num_ctx, i = decode_varint(data, i)
    model: dict = {}
    for _ in range(num_ctx):
        ctx_list = []
        for _ in range(markov_order):
            cp, i = decode_varint(data, i)
            ctx_list.append(cp)
        ctx = tuple(ctx_list)
        num_trans, i = decode_varint(data, i)
        trans: dict = {}
        for _ in range(num_trans):
            nb, i  = decode_varint(data, i)
            cnt, i = decode_varint(data, i)
            trans[nb] = cnt
        model[ctx] = trans

    num_levels, i = decode_varint(data, i)
    sparse_cf = []
    for _ in range(num_levels):
        n, i           = decode_varint(data, i)
        sb_len         = math.ceil(n / 4)
        sb             = data[i:i + sb_len]; i += sb_len
        signs = []
        for k in range(n):
            code = (sb[k // 4] >> ((k % 4) * 2)) & 0x3
            signs.append(0 if code == _SIGN_ZERO else (1 if code == _SIGN_POS else -1))
        level = []
        for s in signs:
            if s == 0:
                level.append((0, []))
            else:
                num_terms, i = decode_varint(data, i)
                terms = []
                for _ in range(num_terms):
                    t, i = decode_varint(data, i)
                    terms.append(t)
                level.append((s, terms))
        sparse_cf.append(level)

    return {
        "original_length": original_length,
        "levels":          levels,
        "cf_depth":        cf_depth,
        "markov_order":    markov_order,
        "adaptive_cf":     adaptive_cf,
        "threshold":       threshold,
        "markov_model":    model,
        "sparse_cf":       sparse_cf,
    }, i


def pack_file_svd(compressed: dict) -> bytes:
    """Serialise a compress_file_svd result dict to a compact byte string."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("pack_file_svd requires numpy") from exc

    lines        = compressed["lines"]
    nrows, ncols = compressed["shape"]
    rank         = compressed["rank"]

    buf  = bytearray([0x02])
    buf += encode_varint(nrows)
    buf += encode_varint(ncols)
    buf += encode_varint(rank)

    buf += np.array(compressed["col_mean"], dtype=np.float32).tobytes()
    buf += np.array(compressed["U"],        dtype=np.float32).flatten().tobytes()
    buf += np.array(compressed["S"],        dtype=np.float32).tobytes()
    buf += np.array(compressed["Vt"],       dtype=np.float32).flatten().tobytes()

    for idx, rec in enumerate(compressed["residuals"]):
        blob  = pack_compressed_string(rec)
        buf  += encode_varint(len(lines[idx]))
        buf  += encode_varint(len(blob))
        buf  += blob

    return bytes(buf)


def unpack_file_svd(data: bytes) -> dict:
    """Deserialise a pack_file_svd blob; returns a compress_file_svd-compatible dict."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("unpack_file_svd requires numpy") from exc

    i = 0
    if data[i] != 0x02:
        raise ValueError(f"expected tag 0x02, got {data[i]:#04x}")
    i += 1
    nrows, i = decode_varint(data, i)
    ncols, i = decode_varint(data, i)
    rank,  i = decode_varint(data, i)

    def _f32(count):
        nonlocal i
        arr = np.frombuffer(data[i:i + count * 4], dtype=np.float32).astype(np.float64)
        i  += count * 4
        return arr

    col_mean = _f32(ncols)
    U_flat   = _f32(nrows * rank).reshape(nrows, rank)
    s_k      = _f32(rank)
    Vt_flat  = _f32(rank * ncols).reshape(rank, ncols)

    lines, residuals = [], []
    for _ in range(nrows):
        line_len, i = decode_varint(data, i)
        blob_len, i = decode_varint(data, i)
        rec, _      = unpack_compressed_string(data, i)
        i          += blob_len
        lines.append("?" * line_len)
        residuals.append(rec)

    return {
        "lines":             lines,
        "rank":              rank,
        "shape":             [nrows, ncols],
        "col_mean":          col_mean.tolist(),
        "U":                 U_flat.tolist(),
        "S":                 s_k.tolist(),
        "Vt":                Vt_flat.tolist(),
        "residuals":         residuals,
        "haar_cf_terms_raw": 0,
        "haar_cf_terms_svd": 0,
        "cf_term_reduction": 0.0,
    }


# ── file I/O ──────────────────────────────────────────────────────────────────

def read_lines_bytes(path: Path) -> List[bytes]:
    return path.read_bytes().splitlines(keepends=True)

def bytes_to_ints(b: bytes) -> List[int]:
    return list(b)

def ints_to_bytes(samples: Sequence[int]) -> bytes:
    return bytes(max(0, min(255, int(v))) for v in samples)

def display_line(line: bytes) -> str:
    try:
        text = line.decode("utf-8", errors="backslashreplace")
    except Exception:
        text = repr(line)
    return text.replace("\r", "\\r").replace("\n", "\\n")

def dump_json(doc: dict) -> str:
    return json.dumps(doc, separators=(",", ":"), sort_keys=False)

def load_coeffs_doc(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format: {doc.get('version')!r}")
    if not isinstance(doc.get("lines"), list):
        raise ValueError("missing 'lines' array")
    return doc

def coeffs_doc_for_file(
    path: Path,
    *,
    verify:     bool,
    program:    str,
    solve:      bool,
    solve_len:  int,
) -> dict:
    lines     = read_lines_bytes(path)
    line_objs = []
    for line_index, line in enumerate(lines, start=1):
        signal = bytes_to_ints(line)
        if program.strip():
            prog = program
        elif solve:
            default_len = max(16, min(64, len(line) or 16))
            prog = solve_program_dp_proxy(
                line, seed=GENOME_SEED, line_index=line_index,
                schedule_len=int(solve_len) if solve_len > 0 else default_len,
            )
        else:
            prog = construct_program_for_line(line, line_index)
        schedule                            = execute_program(prog)
        n_orig, n_pad, levels, coeffs       = lift_forward(signal, GENOME_SEED, schedule)
        packed                              = pack_line(GENOME_SEED, CARRY_POLICY, prog,
                                                        n_orig, n_pad, levels, coeffs)
        if verify:
            sd, _, p2, n2, np2, lv2, c2 = unpack_line(packed)
            recon = lift_inverse(n2, np2, lv2, c2, sd, execute_program(p2))
            if list(map(int, recon)) != list(map(int, signal)):
                raise ValueError(f"roundtrip failed for line {line_index}")
        line_objs.append({"c": str(int(packed))})
    return {"version": FORMAT_VERSION, "source": str(path), "lines": line_objs}

def reconstruct_bytes_from_doc(doc: dict) -> bytes:
    out = bytearray()
    for obj in doc["lines"]:
        sd, _, prog, n, np_, lv, co = unpack_line(int(obj["c"]))
        out.extend(ints_to_bytes(lift_inverse(n, np_, lv, co, sd, execute_program(prog))))
    return bytes(out)


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.callback(invoke_without_command=True)
def cli(
    ctx:        typer.Context,
    input_path: Optional[Path] = typer.Option(None, "--input", "-i",
        exists=True, dir_okay=False, help="Input file (default: codec.py itself)."),
    coeffs_out: Optional[Path] = typer.Option(None, "--coeffs-out", "-o",
        dir_okay=False, help="Write coefficients JSON here."),
    program:    str  = typer.Option("", "--program",
        help="Capsid-VM program for Pascal(mod 8) stencil selection."),
    solve:      bool = typer.Option(False, "--solve",
        help="Use DP solver to generate per-line programs."),
    solve_len:  int  = typer.Option(0, "--solve-len",
        help="Schedule length for --solve (0 = auto)."),
) -> None:
    """Compute per-line Pascal lifting coefficients and print or export them."""
    if ctx.invoked_subcommand is not None:
        return

    path = input_path or Path(__file__).resolve()
    doc  = coeffs_doc_for_file(path, verify=(coeffs_out is not None),
                               program=program, solve=solve, solve_len=solve_len)

    if coeffs_out is not None:
        coeffs_out.write_text(dump_json(doc), encoding="utf-8")
        return

    lines_bytes = read_lines_bytes(path)
    for idx, (line_b, obj) in enumerate(zip(lines_bytes, doc["lines"]), start=1):
        _, _, prog, _, _, _, _ = unpack_line(int(obj["c"]))
        print(f"{idx}: {display_line(line_b)}")
        print(f"  program: {prog}")
        print(f"  coeff:   {obj['c']}")


@app.command("reconstruct")
def cmd_reconstruct(
    coeffs_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    out_path:    Path = typer.Option(..., "--out", "-o"),
) -> None:
    """Reconstruct a file from a coefficients JSON produced by the default command."""
    out_path.write_bytes(reconstruct_bytes_from_doc(load_coeffs_doc(coeffs_path)))


@app.command("compress")
def cmd_compress(
    text:         Optional[str]  = typer.Argument(None,
        help="String to compress (or use --file)."),
    file:         Optional[Path] = typer.Option(None, "--file", "-f",
        exists=True, dir_okay=False, help="Compress each line of this file."),
    levels:       int   = typer.Option(3,   "--levels",    help="Haar wavelet levels."),
    threshold:    float = typer.Option(1.0, "--threshold", help="Coefficient threshold."),
    cf_depth:     int   = typer.Option(5,   "--cf-depth",  help="Continued-fraction depth."),
    markov_order: int   = typer.Option(1,   "--markov",    help="Markov context order."),
) -> None:
    """Compress text with the Markov + Haar wavelet + continued-fraction codec."""
    if file is not None:
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                sc = compress_line(line)
                print(sc)
        return
    if text:
        sc = SparseCompressed(
            text,
            compress_string(text, levels=levels, threshold=threshold,
                            cf_depth=cf_depth, markov_order=markov_order),
            decompress_string(compress_string(text, levels=levels, threshold=threshold,
                                             cf_depth=cf_depth, markov_order=markov_order)),
        )
        print(sc)
        return
    raise typer.BadParameter("provide TEXT argument or --file")



@app.command("svd-compress")
def cmd_svd_compress(
    file:      Path  = typer.Argument(..., exists=True, dir_okay=False,
                   help="File to compress with conjugate-geometry SVD + Haar/CF."),
    rank:      int   = typer.Option(16,  "--rank",      help="SVD rank (singular values to keep)."),
    threshold: float = typer.Option(0.5, "--threshold", help="Haar coefficient threshold."),
    cf_depth:  int   = typer.Option(5,   "--cf-depth",  help="Max continued-fraction depth."),
) -> None:
    """Compress a file via conjugate-geometry masked SVD + Haar/CF residual coding.

    Padding positions are treated as conjugate geometry (masked from column
    means and zeroed before SVD) so the basis captures only genuine character
    structure.  Compares CF-term count of raw Haar vs SVD-residual Haar.
    """
    lines  = file.read_text(encoding="utf-8", errors="replace").splitlines()
    result = compress_file_svd(lines, rank=rank, threshold=threshold, cf_depth=cf_depth)

    L, C       = result["shape"]
    raw_terms  = result["haar_cf_terms_raw"]
    svd_terms  = result["haar_cf_terms_svd"]
    reduction  = result["cf_term_reduction"]

    print(f"file: {file}  ({L} lines x {C} cols, rank={result['rank']})")
    print(f"  raw Haar+CF terms  : {raw_terms}")
    print(f"  SVD Haar+CF terms  : {svd_terms}")
    print(f"  CF-term reduction  : {reduction:.1%}")

    reconstructed = decompress_file_svd(result)
    matches = sum(1 for a, b in zip(lines, reconstructed) if a == b)
    print(f"  roundtrip          : {matches}/{L} lines exact")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
