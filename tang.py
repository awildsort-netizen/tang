#!/usr/bin/env python
"""tang.py

A tiny CLI that:
- reads an input file (defaults to itself)
- computes a per-line multilevel lifting coefficient stream over the raw bytes
- prints/exports coefficients
- reconstructs a file from coefficients only

Notes:
- Uses integer lifting (perfect reconstruction) with a Pascal triangle mod 8
    field selecting local predict/update stencils.
- Coefficients for each line are stored as a single integer (“genome + content”).

Usage:
    python tang.py
    python tang.py --input some.txt --coeffs-out coeffs.json
  python tang.py reconstruct coeffs.json --out reconstructed.bin
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import typer

app = typer.Typer(
    add_completion=False,
    help="Pascal(mod 8) lifting per-line coefficients + reconstruction.",
)


FORMAT_VERSION = "tang-lift-pascal8-v1"

# Genome parameters are currently fixed (lossless).
GENOME_SEED = 0
CARRY_POLICY = 0  # 0 = infinite/lossless (placeholder for future truncation)


class CapsidProgramError(ValueError):
    pass


def cyclic_distance_mod8(a: int, b: int) -> int:
    da = (int(a) - int(b)) & 7
    db = (int(b) - int(a)) & 7
    return int(min(da, db))


def solve_program_dp_proxy(
    line: bytes,
    *,
    seed: int,
    line_index: int,
    schedule_len: int,
    w_fit: float = 1.0,
    w_phi: float = 0.15,
    w_switch: float = 0.08,
    w_prog: float = 0.02,
    max_len: int = 2048,
) -> str:
    """DP schedule solver over states (d,k,phi) with moves +, -, %.

    This is a *least-resistance* proxy solver:
    - It does NOT simulate the full lifting state (too large for DP).
    - It DOES score each selector choice using a local lifting residual proxy
      computed directly from the line bytes under each residue-class stencil.

    The DP lives on a Pascal-like lattice in (d,k) with a phase fiber phi∈Z8.

    Output is a capsid-VM program string compatible with execute_program().
    """

    schedule_len = int(schedule_len)
    if schedule_len <= 0:
        return ""
    if max_len > 0:
        schedule_len = min(schedule_len, int(max_len))

    # Compute fit costs for each selector-call position and residue class.
    # We approximate the lifting pyramid by pure decimation (evens) across levels.
    samples = list(line) if line else [line_index & 0xFF]
    n_orig = len(samples)
    if n_orig == 0:
        samples = [0]
        n_orig = 1
    n_pad = next_pow2(n_orig)
    work = pad_reflect(samples, n_pad)
    levels = (n_pad.bit_length() - 1)

    # Total selector calls for this padded length.
    max_calls = max(0, (2 * n_pad) - 2)
    schedule_len = min(schedule_len, max_calls) if max_calls else 0
    if schedule_len <= 0:
        return ""

    fit_costs: List[List[int]] = [[0 for _ in range(8)] for _ in range(schedule_len)]
    approx = work
    tick = 0
    for _level in range(levels):
        n = len(approx)
        half = n // 2
        even = approx[0::2]
        odd = approx[1::2]

        # Predict selectors: residual = odd - P(even).
        for i in range(half):
            if tick >= schedule_len:
                break
            for sel in range(8):
                (a, b, sh_p), _ = stencils_for_residue(sel)
                e0 = get_reflect(even, i)
                e1 = get_reflect(even, i + 1)
                pred = shift_round(a * e0 + b * e1, sh_p)
                residual = int(get_reflect(odd, i)) - int(pred)
                fit_costs[tick][sel] = int((abs(int(residual)) + 1).bit_length())
            tick += 1

        # Update selectors: leave fit at 0 (low weight / regularizer only).
        for _ in range(half):
            if tick >= schedule_len:
                break
            tick += 1

        approx = even
        if tick >= schedule_len:
            break

    # DP over t in [0..schedule_len], where each step emits exactly one schedule entry
    # (via <expr>+ or <expr>-). k is the count of '+' so far. phi is the phase.
    INF = 1e30
    # dp[t][k][phi][last_op] where last_op: 0=None, 1='+', 2='-'
    dp: List[List[List[List[float]]]] = [
        [[[INF for _ in range(3)] for _ in range(8)] for _ in range(schedule_len + 1)]
        for _ in range(schedule_len + 1)
    ]
    back: Dict[tuple[int, int, int, int], tuple[int, int, int, int, int, str]] = {}
    # back[(t,k,phi,last_op)] = (prev_t, prev_k, prev_phi, prev_last_op, delta_phi, op)

    start_phi = int(line_index) & 7
    dp[0][0][start_phi][0] = 0.0

    for t in range(0, schedule_len):
        for k in range(0, t + 1):
            for phi in range(8):
                for last_op in range(3):
                    base = dp[t][k][phi][last_op]
                    if base >= INF:
                        continue

                    for op in ("+", "-"):
                        k2 = k + (1 if op == "+" else 0)
                        if k2 > t + 1:
                            continue
                        last_op2 = 1 if op == "+" else 2
                        switch = 1.0 if (last_op in (1, 2) and last_op != last_op2) else 0.0

                        for delta_phi in range(8):
                            phi2 = (phi + delta_phi) & 7
                            d2 = t + 1
                            sel = (binom_mod8(seed + d2, k2) + phi2) & 7
                            fit = float(fit_costs[t][sel])
                            strain_phi = 1.0 if delta_phi != 0 else 0.0
                            prog = 1.0
                            cost = base + (w_fit * fit) + (w_phi * strain_phi) + (w_switch * switch) + (w_prog * prog)

                            if cost < dp[d2][k2][phi2][last_op2]:
                                dp[d2][k2][phi2][last_op2] = cost
                                back[(d2, k2, phi2, last_op2)] = (t, k, phi, last_op, delta_phi, op)

    best_cost = INF
    best_state: Optional[tuple[int, int, int, int]] = None
    t = schedule_len
    for k in range(0, schedule_len + 1):
        for phi in range(8):
            for last_op in range(3):
                c = dp[t][k][phi][last_op]
                if c < best_cost:
                    best_cost = c
                    best_state = (t, k, phi, last_op)

    if best_state is None:
        return ""

    steps: List[tuple[int, str]] = []
    cur = best_state
    while cur[0] > 0:
        prev = back[cur]
        _, _, _, _, delta_phi, op = prev
        steps.append((int(delta_phi), str(op)))
        cur = (prev[0], prev[1], prev[2], prev[3])
    steps.reverse()

    # Emit program: start phase, then per-tick optional rotation, then +/- expansions.
    parts: List[str] = [f"{start_phi}%"]
    for delta_phi, op in steps:
        if delta_phi:
            parts.append(f"{int(delta_phi)}%")
        parts.append(f"1{op}")

    # Compress consecutive 1+ / 1- where there were no intervening %.
    compact: List[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok.endswith("%"):
            compact.append(tok)
            i += 1
            continue
        if tok.endswith("+") or tok.endswith("-"):
            op = tok[-1]
            run = int(tok[:-1]) if tok[:-1].isdigit() else None
            if run is None:
                compact.append(tok)
                i += 1
                continue
            total = run
            j = i + 1
            while j < len(parts):
                nxt = parts[j]
                if nxt.endswith("%"):
                    break
                if not (nxt.endswith(op) and nxt[:-1].isdigit()):
                    break
                total += int(nxt[:-1])
                j += 1
            compact.append(f"{total}{op}")
            i = j
            continue
        compact.append(tok)
        i += 1

    return " ".join(compact)


def schedule_len_for_line(line: bytes) -> int:
    """Number of selector calls in lift_forward for a given line (no cycling needed)."""

    n = len(line)
    if n <= 0:
        return 0
    n_pad = next_pow2(n)
    # Total selector calls across levels = sum_{j=0..L-1} n_pad/2^j = 2*n_pad - 2.
    return max(0, (2 * int(n_pad)) - 2)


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
    tokens: Sequence[str],
    pos: int,
    depth_stack: List[int],
    current_depth: int,
    *,
    allow_arith: bool = False,
) -> tuple[int, int]:
    # Pratt-style precedence parser.
    def parse_primary(p: int) -> tuple[int, int]:
        if p >= len(tokens):
            raise CapsidProgramError("unexpected end of expression")
        t = tokens[p]
        if t == "(":
            v, p2 = parse_expr(tokens, p + 1, depth_stack, current_depth, allow_arith=True)
            if p2 >= len(tokens) or tokens[p2] != ")":
                raise CapsidProgramError("missing ')' in expression")
            return v, p2 + 1
        if t == "/":
            # Depth term: top of pushed stack if present, else current depth.
            v = depth_stack[-1] if depth_stack else current_depth
            return int(v), p + 1
        if t == "+":
            v, p2 = parse_primary(p + 1)
            return int(v), p2
        if t == "-":
            v, p2 = parse_primary(p + 1)
            return -int(v), p2
        if t.isdigit():
            return int(t), p + 1
        raise CapsidProgramError(f"unexpected token in expression: {t!r}")

    def precedence(op: str) -> int:
        if op == "^":
            return 3
        if op in ("*", "%"):
            return 2
        if op in ("+", "-"):
            return 1
        return 0

    def apply_op(a: int, op: str, b: int) -> int:
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "%":
            if b == 0:
                raise CapsidProgramError("mod by zero")
            return a % b
        if op == "^":
            if b < 0:
                raise CapsidProgramError("negative exponent")
            return pow(a, b)
        raise CapsidProgramError(f"unknown operator: {op}")

    lhs, pos = parse_primary(pos)

    # At the capsid-VM level, expressions are followed by an opcode token (e.g. `3%`, `10+`, `2* ( ... )`).
    # Since those opcode characters overlap with arithmetic operators, we only parse a single primary by
    # default. Full arithmetic is still supported inside parentheses where `)` provides an unambiguous end.
    if not allow_arith:
        return int(lhs), pos

    def parse_binop_rhs(min_prec: int, lhs_val: int, p: int) -> tuple[int, int]:
        while p < len(tokens):
            op = tokens[p]
            if op not in ("+", "-", "*", "%", "^"):
                break
            prec = precedence(op)
            if prec < min_prec:
                break
            # Right-associative ^
            next_min = prec + (0 if op == "^" else 1)
            rhs, p2 = parse_primary(p + 1)
            rhs, p3 = parse_binop_rhs(next_min, rhs, p2)
            lhs_val = apply_op(lhs_val, op, rhs)
            p = p3
        return lhs_val, p

    lhs, pos = parse_binop_rhs(1, lhs, pos)
    return int(lhs), pos


def execute_program(program: str) -> List[tuple[int, int, int]]:
    """Execute the capsid VM program and return the emitted schedule [(d,s,phi), ...]."""

    program = program.strip()
    if not program:
        return []

    tokens = tokenize(program)
    pos = 0

    d = 0
    s = 0
    phi = 0
    depth_stack: List[int] = []

    emitted: List[tuple[int, int, int]] = []

    def exec_block(p: int) -> int:
        nonlocal d, s, phi
        while p < len(tokens):
            t = tokens[p]
            if t == ")":
                return p
            if t == "/":
                # Push current depth onto stack.
                depth_stack.append(d)
                p += 1
                continue

            # Parse leading expression for an op.
            val, p2 = parse_expr(tokens, p, depth_stack, d)
            if p2 >= len(tokens):
                raise CapsidProgramError("expected opcode after expression")

            op = tokens[p2]
            if op == "*":
                # Repeat: <expr> * ( <block> )
                if p2 + 1 >= len(tokens) or tokens[p2 + 1] != "(":
                    raise CapsidProgramError("expected '(' after '*' for repeat")
                reps = int(val)
                if reps < 0:
                    raise CapsidProgramError("repeat count must be >= 0")
                block_start = p2 + 2
                # Find the end by executing once with a dry-run cursor.
                block_end = exec_block(block_start)
                if block_end >= len(tokens) or tokens[block_end] != ")":
                    raise CapsidProgramError("missing ')' after repeat block")
                for _ in range(reps):
                    exec_block(block_start)
                p = block_end + 1
                continue

            if op == "+":
                reps = int(val)
                if reps < 0:
                    raise CapsidProgramError("expand count must be >= 0")
                for _ in range(reps):
                    d += 1
                    s += 1
                    emitted.append((d, s, phi))
                p = p2 + 1
                continue

            if op == "-":
                reps = int(val)
                if reps < 0:
                    raise CapsidProgramError("expand count must be >= 0")
                for _ in range(reps):
                    d += 1
                    emitted.append((d, s, phi))
                p = p2 + 1
                continue

            if op == "%":
                phi = (phi + int(val)) & 7
                p = p2 + 1
                continue

            if op == "^":
                # Carry policy is recorded but not yet applied.
                _ = int(val)
                p = p2 + 1
                continue

            raise CapsidProgramError(f"unexpected opcode: {op!r}")

        return p

    pos = exec_block(pos)
    if pos != len(tokens):
        raise CapsidProgramError("unexpected trailing tokens")
    return emitted


def construct_program_for_line(line: bytes, line_index: int) -> str:
    """Construct a small capsid-VM program for a specific line.

    This is deterministic and meant to provide a per-line "grammar expression" that
    drives the (d,s,phi) schedule. It does not attempt to compress the line; it
    just derives a compact, structured program from the bytes.

    Strategy:
    - Start with a phase rotation based on line index.
    - Run-length encode byte parity (odd -> '+', even -> '-').
    - Rotate phase by (byte mod 8) at run boundaries.
    """

    b = list(line)
    if not b:
        return f"{line_index & 7}% 1-"

    parts: List[str] = [f"{line_index & 7}%"]
    i = 0
    while i < len(b):
        first = b[i]
        parity = first & 1
        op = "+" if parity else "-"

        run = 1
        i += 1
        while i < len(b) and ((b[i] & 1) == parity):
            run += 1
            i += 1

        parts.append(f"{first & 7}%")
        parts.append(f"{run}{op}")

    return " ".join(parts)


def display_line(line: bytes) -> str:
    # Keep this single-line and safe for arbitrary bytes.
    try:
        text = line.decode("utf-8", errors="backslashreplace")
    except Exception:
        text = repr(line)
    return text.replace("\r", "\\r").replace("\n", "\\n")


def shift_round(x: int, bits: int) -> int:
    """Symmetric rounding for division by 2**bits using shifts.

    This avoids "fractional stencil then //" style code while remaining deterministic.
    """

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


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << ((n - 1).bit_length())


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


def binom_mod8(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)
    c = 1
    for i in range(1, k + 1):
        c = (c * (n - k + i)) // i
    return int(c % 8)


def binom(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)
    c = 1
    for i in range(1, k + 1):
        c = (c * (n - k + i)) // i
    return int(c)


def pascal_row(n: int, mod: Optional[int] = None) -> List[int]:
    row = [binom(n, k) for k in range(n + 1)]
    if mod is None:
        return row
    m = int(mod)
    if m <= 0:
        raise ValueError("mod must be positive")
    return [int(x % m) for x in row]


def forward_difference_weights(order: int, mod: Optional[int] = None) -> List[int]:
    """Weights for the order-th forward difference.

    Δ^d f(x) = Σ_{k=0..d} (-1)^{d-k} C(d,k) f(x+k)
    """

    d = int(order)
    if d < 0:
        raise ValueError("order must be nonnegative")
    weights = [((-1) ** (d - k)) * binom(d, k) for k in range(d + 1)]
    if mod is None:
        return [int(w) for w in weights]
    m = int(mod)
    if m <= 0:
        raise ValueError("mod must be positive")
    return [int(w % m) for w in weights]


def carry_count_base_p(n: int, k: int, p: int) -> int:
    """Number of carries when adding k and (n-k) in base p.

    By Kummer's theorem, this equals v_p(C(n,k)) when p is prime.
    """

    base = int(p)
    if base <= 1:
        raise ValueError("base must be >= 2")
    if k < 0 or k > n:
        return 0
    a = int(k)
    b = int(n - k)
    carries = 0
    carry = 0
    while a > 0 or b > 0 or carry:
        da = a % base
        db = b % base
        if da + db + carry >= base:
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
        raise ValueError("order must be nonnegative")
    step = float(h)
    if step == 0.0:
        raise ValueError("h must be nonzero")
    weights = forward_difference_weights(d)
    s = 0.0
    for k, w in enumerate(weights):
        s += float(w) * float(f(x0 + k * step))
    return s / (step**d if d else 1.0)


def stencils_for_residue(r: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    # Returns (predict(a,b,shift_bits), update(c,d,shift_bits))
    # Predict uses even[i], even[i+1]; update uses odd[i-1], odd[i].
    table: dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
        # 1/2, 1/4 are implemented as shift_round(x, 1) / shift_round(x, 2)
        0: ((1, 1, 1), (1, 1, 2)),
        1: ((1, 0, 1), (1, 0, 1)),
        2: ((1, -1, 1), (1, 1, 1)),
        3: ((2, -1, 1), (1, 2, 1)),
        4: ((1, 1, 1), (1, 1, 1)),
        5: ((-1, 2, 1), (2, 1, 1)),
        6: ((-1, 1, 1), (1, -1, 1)),
        7: ((0, 1, 1), (0, 1, 1)),
    }
    return table[int(r) & 7]


def lift_forward(values: Sequence[int], seed: int, schedule: Sequence[tuple[int, int, int]]) -> tuple[int, int, int, List[int]]:
    """Forward multilevel lifting.

    Returns (n_orig, n_pad, levels, coeff_stream)
    where coeff_stream = [approx_coarsest..., detail_level_L-1..., ..., detail_level_0...]
    """

    n_orig = len(values)
    if n_orig == 0:
        return 0, 0, 0, []

    n_pad = next_pow2(n_orig)
    work = pad_reflect(values, n_pad)
    levels = (n_pad.bit_length() - 1)

    approx = work
    details: List[List[int]] = []

    sched = list(schedule)
    sched_i = 0

    def next_selector(fallback_level: int, fallback_i: int) -> int:
        nonlocal sched_i
        if sched:
            d, s, phi = sched[sched_i % len(sched)]
            sched_i += 1
            r = binom_mod8(seed + int(d), int(s))
            return (r + int(phi)) & 7
        # Fallback: previous deterministic selector.
        r = binom_mod8(seed + fallback_level + fallback_i + 1, fallback_level + 1)
        return int(r) & 7

    for level in range(levels):
        even = approx[0::2]
        odd = approx[1::2]

        # Predict: odd -= P(even)
        for i in range(len(odd)):
            sel = next_selector(level, i)
            (a, b, sh_p), _ = stencils_for_residue(sel)
            e0 = get_reflect(even, i)
            e1 = get_reflect(even, i + 1)
            pred = shift_round(a * e0 + b * e1, sh_p)
            odd[i] = int(odd[i]) - pred

        # Update: even += U(odd)
        for i in range(len(even)):
            sel = next_selector(level, i)
            _, (c, d, sh_u) = stencils_for_residue(sel)
            d0 = get_reflect(odd, i - 1) if odd else 0
            d1 = get_reflect(odd, i) if odd else 0
            upd = shift_round(c * d0 + d * d1, sh_u)
            even[i] = int(even[i]) + upd

        details.append(odd)
        approx = even

    # Flatten: approx at the end is coarsest.
    stream: List[int] = []
    stream.extend(int(x) for x in approx)
    for level in reversed(range(levels)):
        stream.extend(int(x) for x in details[level])

    return n_orig, n_pad, levels, stream


def lift_inverse(n_orig: int, n_pad: int, levels: int, stream: Sequence[int], seed: int, schedule: Sequence[tuple[int, int, int]]) -> List[int]:
    if n_orig == 0:
        return []
    if n_pad <= 0 or (n_pad & (n_pad - 1)) != 0:
        raise ValueError("n_pad must be a power of two")
    if levels != (n_pad.bit_length() - 1):
        raise ValueError("levels does not match n_pad")

    # Split stream back into approx + details.
    idx = 0
    approx_len = n_pad >> levels
    approx = [int(x) for x in stream[idx : idx + approx_len]]
    idx += approx_len

    details: List[List[int]] = []
    for level in reversed(range(levels)):
        dlen = n_pad >> (level + 1)
        details.append([int(x) for x in stream[idx : idx + dlen]])
        idx += dlen
    # details currently from level=levels-1 .. 0

    sched = list(schedule)
    sched_i = 0

    def next_selector(fallback_level: int, fallback_i: int) -> int:
        nonlocal sched_i
        if sched:
            d, s, phi = sched[sched_i % len(sched)]
            sched_i += 1
            r = binom_mod8(seed + int(d), int(s))
            return (r + int(phi)) & 7
        r = binom_mod8(seed + fallback_level + fallback_i + 1, fallback_level + 1)
        return int(r) & 7

    # Reconstruct from coarsest to finest.
    for inv_level, odd in enumerate(details):
        level = levels - 1 - inv_level
        even = approx

        # Inverse update: even -= U(odd)
        for i in range(len(even)):
            sel = next_selector(level, i)
            _, (c, d, sh_u) = stencils_for_residue(sel)
            d0 = get_reflect(odd, i - 1) if odd else 0
            d1 = get_reflect(odd, i) if odd else 0
            upd = shift_round(c * d0 + d * d1, sh_u)
            even[i] = int(even[i]) - upd

        # Inverse predict: odd += P(even)
        for i in range(len(odd)):
            sel = next_selector(level, i)
            (a, b, sh_p), _ = stencils_for_residue(sel)
            e0 = get_reflect(even, i)
            e1 = get_reflect(even, i + 1)
            pred = shift_round(a * e0 + b * e1, sh_p)
            odd[i] = int(odd[i]) + pred

        # Merge even/odd.
        merged: List[int] = []
        for i in range(len(even)):
            merged.append(int(even[i]))
            if i < len(odd):
                merged.append(int(odd[i]))
        approx = merged

    return approx[:n_orig]


def zigzag_encode(x: int) -> int:
    return x * 2 if x >= 0 else (-x) * 2 - 1


def zigzag_decode(u: int) -> int:
    return (u // 2) if (u % 2 == 0) else -((u + 1) // 2)


def encode_varint(u: int) -> bytes:
    if u < 0:
        raise ValueError("varint only supports nonnegative")
    out = bytearray()
    while True:
        b = u & 0x7F
        u >>= 7
        if u:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def decode_varint(data: bytes, start: int) -> tuple[int, int]:
    shift = 0
    u = 0
    i = start
    while True:
        if i >= len(data):
            raise ValueError("truncated varint")
        b = data[i]
        i += 1
        u |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return u, i
        shift += 7
        if shift > 10_000:
            raise ValueError("varint too large")


def pack_line(seed: int, carry_policy: int, program: str, n_orig: int, n_pad: int, levels: int, coeffs: Sequence[int]) -> int:
    # Encode as bytes then interpret as big-endian integer.
    buf = bytearray()
    buf.extend(encode_varint(seed))
    buf.extend(encode_varint(carry_policy))
    program_bytes = program.encode("utf-8")
    buf.extend(encode_varint(len(program_bytes)))
    buf.extend(program_bytes)
    buf.extend(encode_varint(n_orig))
    buf.extend(encode_varint(n_pad))
    buf.extend(encode_varint(levels))
    for x in coeffs:
        buf.extend(encode_varint(zigzag_encode(int(x))))
    # Prefix with 1 to avoid losing leading zeros on int conversion.
    return int.from_bytes(b"\x01" + bytes(buf), "big")


def unpack_line(packed: int) -> tuple[int, int, str, int, int, int, List[int]]:
    b = int(packed).to_bytes((int(packed).bit_length() + 7) // 8, "big")
    if not b or b[0] != 1:
        raise ValueError("invalid packed line")
    data = b[1:]
    i = 0
    seed, i = decode_varint(data, i)
    carry_policy, i = decode_varint(data, i)
    prog_len, i = decode_varint(data, i)
    prog_len = int(prog_len)
    if prog_len < 0 or i + prog_len > len(data):
        raise ValueError("invalid program length")
    program = data[i : i + prog_len].decode("utf-8")
    i += prog_len
    n_orig, i = decode_varint(data, i)
    n_pad, i = decode_varint(data, i)
    levels, i = decode_varint(data, i)
    coeff_count = n_pad
    coeffs: List[int] = []
    for _ in range(coeff_count):
        u, i = decode_varint(data, i)
        coeffs.append(zigzag_decode(u))
    if i != len(data):
        # Allow future extensions by ignoring trailing bytes? Keep strict for now.
        raise ValueError("extra data in packed line")
    return int(seed), int(carry_policy), str(program), int(n_orig), int(n_pad), int(levels), coeffs


def read_lines_bytes(path: Path) -> List[bytes]:
    data = path.read_bytes()
    # Keepends=True so reconstruction preserves original newlines exactly.
    return data.splitlines(keepends=True)


def bytes_to_ints(b: bytes) -> List[int]:
    return list(b)


def ints_to_bytes(samples: Sequence[int]) -> bytes:
    out = bytearray(len(samples))
    for i, v in enumerate(samples):
        x = int(v)
        if x < 0:
            x = 0
        elif x > 255:
            x = 255
        out[i] = x
    return bytes(out)


def line_coeffs_to_json_obj(packed: int) -> dict:
    # Store as decimal string to avoid JSON number limitations in other tools.
    return {"c": str(int(packed))}


def line_coeffs_from_json_obj(obj: dict) -> int:
    return int(obj["c"])


def coeffs_doc_for_file(
    path: Path,
    *,
    verify: bool,
    program: str,
    solve: bool,
    solve_len: int,
) -> dict:
    lines = read_lines_bytes(path)
    line_objs: List[dict] = []

    for line_index, line in enumerate(lines, start=1):
        signal = bytes_to_ints(line)

        if program.strip():
            program_for_line = program
        elif solve:
            # Default schedule length: small but data-dependent.
            default_len = max(16, min(64, len(line) if line else 16))
            schedule_len = int(solve_len) if int(solve_len) > 0 else int(default_len)
            program_for_line = solve_program_dp_proxy(
                line,
                seed=GENOME_SEED,
                line_index=line_index,
                schedule_len=schedule_len,
            )
        else:
            program_for_line = construct_program_for_line(line, line_index)

        schedule = execute_program(program_for_line)
        n_orig, n_pad, levels, coeffs = lift_forward(signal, GENOME_SEED, schedule)
        packed = pack_line(GENOME_SEED, CARRY_POLICY, program_for_line, n_orig, n_pad, levels, coeffs)
        if verify:
            seed, carry_policy, program2, n2, n_pad2, levels2, coeffs2 = unpack_line(packed)
            _ = carry_policy
            schedule2 = execute_program(program2)
            recon = lift_inverse(n2, n_pad2, levels2, coeffs2, seed, schedule2)
            if list(map(int, recon)) != list(map(int, signal)):
                raise ValueError(f"roundtrip failed for line {line_index}")
        line_objs.append(line_coeffs_to_json_obj(packed))

    return {
        "version": FORMAT_VERSION,
        "source": str(path),
        "lines": line_objs,
    }


def dump_json(doc: dict) -> str:
    # Compact JSON by default; this is meant for machine consumption.
    return json.dumps(doc, separators=(",", ":"), sort_keys=False)


def load_coeffs_doc(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported coefficients format: {doc.get('version')!r} (expected {FORMAT_VERSION!r})"
        )
    if not isinstance(doc.get("lines"), list):
        raise ValueError("Invalid coefficients file: missing 'lines' array")
    return doc


def reconstruct_bytes_from_doc(doc: dict) -> bytes:
    out = bytearray()
    for line_obj in doc["lines"]:
        packed = line_coeffs_from_json_obj(line_obj)
        seed, carry_policy, program, n_orig, n_pad, levels, coeffs = unpack_line(packed)
        _ = carry_policy  # reserved for future lossy mode
        schedule = execute_program(program)
        samples = lift_inverse(n_orig, n_pad, levels, coeffs, seed, schedule)
        out.extend(ints_to_bytes(samples))
    return bytes(out)


@app.callback(invoke_without_command=True)
def cli(
    ctx: typer.Context,
    input_path: Optional[Path] = typer.Option(
        None,
        "--input",
        "-i",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Input file to analyze (defaults to tang.py itself).",
    ),
    coeffs_out: Optional[Path] = typer.Option(
        None,
        "--coeffs-out",
        "-o",
        dir_okay=False,
        writable=True,
        help="Write coefficients JSON to this path.",
    ),
    program: str = typer.Option(
        "",
        "--program",
        help="Capsid VM program used to drive Pascal(mod 8) stencil selection.",
    ),
    solve: bool = typer.Option(
        False,
        "--solve",
        help="Use DP schedule solver (proxy energy) to generate per-line programs when --program is empty.",
    ),
    solve_len: int = typer.Option(
        0,
        "--solve-len",
        min=0,
        help="Schedule length used by --solve (0 = heuristic default).",
    ),
) -> None:
    """Default command: compute per-line lifting coefficients and print them (or write JSON)."""

    if ctx.invoked_subcommand is not None:
        return

    path = input_path or Path(__file__).resolve()
    lines_bytes = read_lines_bytes(path)
    doc = coeffs_doc_for_file(
        path,
        verify=(coeffs_out is not None),
        program=program,
        solve=solve,
        solve_len=solve_len,
    )

    if coeffs_out is not None:
        payload = dump_json(doc)
        coeffs_out.write_text(payload, encoding="utf-8")
        return

    # Default: line-wise display including original line content.
    for idx, (line_b, line_obj) in enumerate(zip(lines_bytes, doc["lines"]), start=1):
        print(f"{idx}: {display_line(line_b)}")
        packed = int(line_obj["c"])
        _, _, program_for_line, _, _, _, _ = unpack_line(packed)
        print(f"  program: {program_for_line}")
        print(f"  coeff: {line_obj['c']}")


@app.command("reconstruct")
def reconstruct(
    coeffs_path: Path = typer.Argument(
        ..., exists=True, dir_okay=False, readable=True, help="Coefficients JSON file."
    ),
    out_path: Path = typer.Option(
        ..., "--out", "-o", dir_okay=False, help="Output file to write."
    ),
) -> None:
    """Reconstruct a file using only the coefficients JSON."""

    doc = load_coeffs_doc(coeffs_path)
    data = reconstruct_bytes_from_doc(doc)
    out_path.write_bytes(data)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
