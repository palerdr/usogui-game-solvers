# Copyright 2026 The STL authors
"""The scalar leap reference that the leap and leap kernel tests share.

``fma`` and ``solve_stage`` are the reference for numerical parity tests.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
from numba import njit
from numba.core import types
from numba.extending import intrinsic

from stl.leap import GAP, StageResult, solve_lp, stage_matrix

if TYPE_CHECKING:
    from llvmlite.ir import IRBuilder, Value


@intrinsic
def _fma(
    _typingctx: object, a: types.Type, b: types.Type, c: types.Type
) -> tuple | None:
    """We return a*b+c with one rounding."""
    if not (a == types.float64 and b == types.float64 and c == types.float64):
        return None

    def codegen(
        _context: object,
        builder: IRBuilder,
        _signature: object,
        args: tuple[Value, Value, Value],
    ) -> Value:
        return cast("Value", builder.fma(*args))

    return types.float64(types.float64, types.float64, types.float64), codegen


@njit(cache=True)
def _fused(a: float, b: float, c: float) -> float:
    return _fma(a, b, c)  # pyright: ignore[reportCallIssue] -- intrinsic removes typing context.


def fma(a: float, b: float, c: float) -> float:
    """We return a*b+c with one rounding and raise the errors of math.fma."""
    x, y, z = float(a), float(b), float(c)
    r = _fused(x, y, z)
    if math.isnan(r):
        if not (math.isnan(x) or math.isnan(y) or math.isnan(z)):
            message = "invalid operation in fma"
            raise ValueError(message)
    elif math.isinf(r) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
        message = "overflow in fma"
        raise OverflowError(message)
    return r


CERT_RADIUS = 1e-10


def solve_stage(
    s: np.ndarray | list[float],
    f: float,
    window: bool,
    *,
    allow_lp: bool = True,
) -> StageResult:
    s = np.asarray(s, dtype=np.float64)
    if s.shape != (60,) or not np.isfinite(s).all() or not math.isfinite(f):
        message = "stage needs 60 finite successes and a finite failure"
        raise ValueError(message)
    f = float(f)
    s = list(map(float, s))
    lo, hi = min(s), max(s)
    lower, upper = max(lo, min(f, s[0])), min(hi, max(f, s[0]))
    if window:
        lower, upper = max(lower, f), max(upper, f)
    kind = 0
    if upper - lower <= GAP:
        value = (lower + upper) / 2
        if window and f >= (max(lo, min(f, s[0])) + min(hi, max(f, s[0]))) / 2:
            kind = 2
        return StageResult(value, kind, lower, upper)
    d = s[0] - f
    if abs(d) >= 1e-12:
        b = [0.0] + [(s[k - 1] - s[k]) / d for k in range(1, 60)]
        r = [1.0]
        for k in range(1, 60):
            acc = 0.0
            try:
                for j in range(k):
                    acc = fma(b[k - j], r[j], acc)
            except (OverflowError, ValueError):
                acc = math.nan
            r.append(acc)
            if not math.isfinite(acc):
                break
        q = [max(x, 0.0) if math.isfinite(x) else math.nan for x in reversed(r)]
        total = sum(q)
        if math.isfinite(total) and total > 0:
            if min(r) >= 0 and lo >= -2 and hi <= 2 and abs(f) <= 2 and abs(d) >= GAP:
                value = f + d / total
                lower, upper = value - CERT_RADIUS, value + CERT_RADIUS
            else:
                q = np.array(q) / total
                payoffs = stage_matrix(s, f, False) @ q
                lower, upper = float(payoffs.min()), float(payoffs.max())
                value = (lower + upper) / 2
            if window:
                lower, upper = max(lower, f), max(upper, f)
                kind = 2 if f >= value else 1
                value = max(value, f)
            else:
                kind = 1
            if math.isfinite(upper - lower) and upper - lower <= GAP:
                return StageResult(value, kind, lower, upper)
    if allow_lp:
        return solve_lp(s, f, window)
    return StageResult(math.nan, 255, -math.inf, math.inf)
