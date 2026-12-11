"""Small, dependency-free statistics for paired ABBA rounds.

The Student-t interval is used where a percentile bootstrap is unreliable: with
few rounds, bootstrap means cannot leave the range of the observed rounds, so a
percentile interval is far too narrow (about 0.63x a t-interval at n=5) and its
coverage cannot be raised by asking for a higher confidence level.
"""
from __future__ import annotations

import math
from typing import Sequence


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF by bisection (monotone, accurate to ~1e-12)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    low, high = 0.0, 1.0
    while t_cdf(high, df) < p:
        high *= 2.0
        if high > 1e12:
            return math.inf
    for _ in range(200):
        mid = (low + high) / 2.0
        if t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
        if high - low < 1e-12 * max(1.0, high):
            break
    return (low + high) / 2.0


def t_interval_on_logs(logs: Sequence[float], confidence: float) -> dict[str, float] | None:
    """Two-sided Student-t interval for the mean of per-round log ratios, in ratio space.

    Returns None with fewer than two rounds or non-finite input. Zero spread gives
    a degenerate interval: that reflects the observed rounds, not certainty.
    """
    values = [float(v) for v in logs]
    n = len(values)
    if n < 2 or not all(math.isfinite(v) for v in values) or not 0.0 < confidence < 1.0:
        return None
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    half = t_ppf(1.0 - (1.0 - confidence) / 2.0, n - 1) * math.sqrt(var / n)
    try:
        return {
            "ratio": math.exp(mean),
            "lower": math.exp(mean - half),
            "upper": math.exp(mean + half),
            "confidence": confidence,
            "df": n - 1,
            "rounds": n,
            "method": "paired_round_student_t",
        }
    except OverflowError:
        return None
