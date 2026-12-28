"""Fixed work, paired log ratios and an independent multi-workload confirmation."""
from __future__ import annotations

import math
from statistics import median

from cpu_xray.stats import t_interval_on_logs


COLUMNS = ("repetitions", "wall_ns", "thread_ns", "cycles", "instructions", "cache_misses", "branch_misses")


def summarize(rows, confidence):
    """Treat each ABBA/BAAB quartet as one observation, never four."""
    if (len(rows) < 8 or len(rows) % 4 or any(len(r) != len(COLUMNS) for r in rows)
            or any(not all(type(x) is int and x > 0 for x in r[:3]) for r in rows)
            or len({r[0] for r in rows}) != 1):
        raise ValueError("Incomplete or unequal work in measurement")
    baseline, candidate = [], []
    for i in range(0, len(rows), 4):
        a, b, c, d = rows[i:i+4]
        outside, inside = (baseline, candidate) if i % 8 == 0 else (candidate, baseline)
        outside.extend((a, d))
        inside.extend((b, c))
    result = {"intervals": {}, "per_call": {}, "rows": rows}
    for idx, name in enumerate(COLUMNS[1:], 1):
        values = [r[idx] for r in rows]
        if any(v is None for v in values):
            continue
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("Invalid counter value")
        x, y = ([r[idx] for r in arm] for arm in (baseline, candidate))
        result["per_call"][name] = [median(arm) / rows[0][0] for arm in (x, y)]
        if min(values) > 0:
            logs = [0.5 * (math.log(x[j]/y[j]) + math.log(x[j+1]/y[j+1])) for j in range(0, len(x), 2)]
            interval = t_interval_on_logs(logs, confidence)
            if interval:
                result["intervals"][name] = interval
    if not all(k in result["intervals"] for k in ("wall_ns", "thread_ns")):
        raise ValueError("Timing interval unavailable")
    costs = result["per_call"]
    if "cycles" in costs and "instructions" in costs and min(costs["cycles"]) > 0:
        result["ipc"] = [i/c for i, c in zip(costs["instructions"], costs["cycles"])]
    return result


def parse(text, sizes, rounds, confidence):
    rows = [[int(v) if v != "-" else None for v in line.split()] for line in text.splitlines()]
    block = 4 * rounds
    if len(rows) != block * len(sizes):
        raise ValueError("Missing or extra timing rounds")
    return {str(n): summarize(rows[i*block:(i+1)*block], confidence) for i, n in enumerate(sizes)}


def metrics(with_cycles):
    return ("wall_ns", "thread_ns", "cycles") if with_cycles else ("wall_ns", "thread_ns")


def score(cases, with_cycles):
    """Worst lower bound across input sizes and available required metrics."""
    return min(c["intervals"].get(k, {}).get("lower", 0.0)
               for c in cases.values() for k in metrics(with_cycles))


def decide(before, fresh, after, with_cycles):
    """Fail closed on dropped counters, unstable controls or a single regression."""
    if not fresh or before.keys() != fresh.keys() or fresh.keys() != after.keys():
        raise ValueError("Confirmation and controls must cover the same sizes")
    reasons = []
    for size, sample in fresh.items():
        for metric in metrics(with_cycles):
            controls = [window[size]["intervals"].get(metric) for window in (before, after)]
            effect = sample["intervals"].get(metric)
            if not all(controls) or not effect:
                reasons.append(f"{size} {metric} missing")
                continue
            noise = max(max(1-c["lower"], c["upper"]-1) for c in controls)
            if noise > 0.25 or not all(c["lower"] <= 1 <= c["upper"] for c in controls):
                reasons.append(f"{size} {metric} unstable control")
            if effect["lower"] <= max(1.02, 1+noise):
                reasons.append(f"{size} {metric} gain within threshold")
    return reasons


def feedback(cases):
    """Single-thread region diagnostics. Never infer a bottleneck from missing data."""
    signals = []
    for n, case in cases.items():
        intervals = case["intervals"]
        if "instructions" in intervals and intervals["instructions"]["lower"] > 1.02:
            if intervals["wall_ns"]["lower"] <= 1:
                signals.append(f"{n} fewer instructions without a clear wall-time gain")
        for event in ("cache_misses", "branch_misses"):
            if event in intervals and intervals[event]["upper"] < 0.95:
                signals.append(f"{n} increased {event}")
    return signals
