"""Read existing benchmark results into one table and compare two runs.

Supported inputs (detected from content):

- hyperfine `--export-json`
- Google Benchmark `--benchmark_format=json` / `--benchmark_out`
- Criterion: a `target/criterion` directory (or one `estimates.json`); per-iteration
  samples come from `sample.json` when present
- pytest-benchmark `--benchmark-json` (samples when saved with `--benchmark-save-data`)
- `go test -bench` text output (repeat with `-count N` for samples)

All times are normalized to nanoseconds per iteration (per run for hyperfine).

A comparison of two separate captures is *diagnostic*: the runs were not
interleaved, there is no A/A control, and machine state may have drifted
between them. Where both sides have at least two samples, the interval is a
Welch t-interval on log times (unpaired); otherwise only the ratio is given.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

from .stats import t_ppf

_UNIT_NS = {"ns": 1.0, "us": 1e3, "µs": 1e3, "ms": 1e6, "s": 1e9}
_GO_LINE = re.compile(r"^(Benchmark\S+?)(?:-\d+)?\s+(\d+)\s+([0-9.]+)\s+ns/op(.*)$")


def _entry(source: str, samples: list[float], point: float | None = None, **extra: Any) -> dict[str, Any]:
    samples = [float(v) for v in samples if v is not None and v > 0]
    if point is None:
        point = statistics.median(samples) if samples else None
    return {"source": source, "unit": "ns", "point_ns": point, "samples_ns": samples, **extra}


def _hyperfine(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for result in data.get("results") or []:
        times = [t * 1e9 for t in result.get("times") or []]
        point = result.get("median", result.get("mean"))
        out[str(result.get("command"))] = _entry("hyperfine", times, point * 1e9 if point else None,
                                                 statistic="median per run")
    return out


def _google_benchmark(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for bench in data.get("benchmarks") or []:
        if bench.get("run_type", "iteration") != "iteration" or bench.get("error_occurred"):
            continue
        scale = _UNIT_NS.get(bench.get("time_unit", "ns"), 1.0)
        name = bench.get("run_name") or bench.get("name")
        grouped.setdefault(str(name), []).append(float(bench.get("cpu_time", bench.get("real_time", 0))) * scale)
    return {name: _entry("google-benchmark", values, statistic="cpu_time per iteration; median of repetitions")
            for name, values in grouped.items()}


def _pytest_benchmark(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for bench in data.get("benchmarks") or []:
        stats = bench.get("stats") or {}
        samples = [v * 1e9 for v in stats.get("data") or []]
        point = stats.get("median", stats.get("mean"))
        out[str(bench.get("fullname") or bench.get("name"))] = _entry(
            "pytest-benchmark", samples, point * 1e9 if point else None, statistic="median per round")
    return out


def _criterion_file(path: Path, root: Path) -> tuple[str, dict[str, Any]]:
    estimates = json.loads(path.read_text())
    bench_dir = path.parent.parent if path.parent.name in ("new", "base") else path.parent
    try:
        name = str(bench_dir.relative_to(root)) or bench_dir.name
    except ValueError:
        name = bench_dir.name
    samples: list[float] = []
    sample_file = path.parent / "sample.json"
    if sample_file.is_file():
        sample = json.loads(sample_file.read_text())
        samples = [t / n for t, n in zip(sample.get("times") or [], sample.get("iters") or []) if n]
    median = (estimates.get("median") or {}).get("point_estimate")
    mean = estimates.get("mean") or {}
    ci = mean.get("confidence_interval") or {}
    return name, _entry("criterion", samples, median, statistic="median per iteration",
                        criterion_mean_ci_ns=[ci.get("lower_bound"), ci.get("upper_bound")])


def _go_bench(text: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for line in text.splitlines():
        match = _GO_LINE.match(line.strip())
        if match:
            grouped.setdefault(match.group(1), []).append(float(match.group(3)))
    return {name: _entry("go-test", values, statistic="ns/op; median of -count runs")
            for name, values in grouped.items()}


def load_results(path: str | Path) -> dict[str, dict[str, Any]]:
    """Benchmark name -> normalized entry, from a file or a Criterion directory."""
    path = Path(path)
    if path.is_dir():
        found = sorted(path.rglob("new/estimates.json"))
        if not found:
            raise ValueError(f"no Criterion `new/estimates.json` under {path}")
        return dict(_criterion_file(p, path) for p in found)
    text = path.read_text(errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        results = _go_bench(text)
        if not results:
            raise ValueError(f"{path}: not JSON and no `go test -bench` lines") from None
        return results
    if isinstance(data, dict) and "results" in data and all("command" in r for r in data["results"] or [{}]):
        return _hyperfine(data)
    if isinstance(data, dict) and "benchmarks" in data and "context" in data and "machine_info" not in data:
        return _google_benchmark(data)
    if isinstance(data, dict) and "benchmarks" in data and "machine_info" in data:
        return _pytest_benchmark(data)
    if isinstance(data, dict) and "mean" in data and "median" in data:
        return dict([_criterion_file(path, path.parent)])
    raise ValueError(f"{path}: unrecognized benchmark format")


def _welch_log_interval(base: list[float], cand: list[float], confidence: float = 0.95) -> dict[str, Any] | None:
    if len(base) < 2 or len(cand) < 2:
        return None
    lb, lc = [math.log(v) for v in base], [math.log(v) for v in cand]
    vb, vc = statistics.variance(lb) / len(lb), statistics.variance(lc) / len(lc)
    diff = statistics.fmean(lb) - statistics.fmean(lc)  # log(base/cand): > 0 means candidate faster
    se = math.sqrt(vb + vc)
    if se == 0:
        return {"lower": math.exp(diff), "upper": math.exp(diff), "df": None}
    df = (vb + vc) ** 2 / ((vb ** 2) / (len(lb) - 1) + (vc ** 2) / (len(lc) - 1)) if (vb or vc) else len(lb) + len(lc) - 2
    q = t_ppf(0.5 + confidence / 2, max(1.0, df))
    return {"lower": math.exp(diff - q * se), "upper": math.exp(diff + q * se), "df": round(df, 1)}


def compare_results(base: dict[str, dict[str, Any]], cand: dict[str, dict[str, Any]],
                    *, threshold: float = 1.02) -> dict[str, Any]:
    rows = []
    for name in sorted(set(base) & set(cand)):
        b, c = base[name], cand[name]
        speedup = (b["point_ns"] / c["point_ns"]) if b.get("point_ns") and c.get("point_ns") else None
        interval = _welch_log_interval(b["samples_ns"], c["samples_ns"])
        if interval is None or speedup is None:
            verdict = "NO_INTERVAL"
        elif interval["lower"] >= threshold:
            verdict = "FASTER"
        elif interval["upper"] <= 1.0 / threshold:
            verdict = "SLOWER"
        elif 1.0 / threshold <= interval["lower"] and interval["upper"] <= threshold:
            verdict = "NEAR_PARITY"
        else:
            verdict = "UNRESOLVED"
        rows.append({"name": name, "baseline_ns": b.get("point_ns"), "candidate_ns": c.get("point_ns"),
                     "speedup": speedup, "interval_95": interval, "verdict": verdict,
                     "samples": [len(b["samples_ns"]), len(c["samples_ns"])]})
    speedups = [r["speedup"] for r in rows if r["speedup"]]
    return {
        "rows": rows,
        "only_in_baseline": sorted(set(base) - set(cand)),
        "only_in_candidate": sorted(set(cand) - set(base)),
        "geomean_speedup": math.exp(statistics.fmean(math.log(s) for s in speedups)) if speedups else None,
        "threshold": threshold,
        "caveat": ("Diagnostic: two separate captures, not interleaved and without an A/A control; drift "
                   "between captures is indistinguishable from a change. Intervals are unpaired Welch "
                   "t-intervals on log times and say nothing about such drift. Use `abba` for acceptance."),
    }


def _fmt_ns(value: float | None) -> str:
    if value is None:
        return "-"
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("us", 1e3)):
        if value >= scale:
            return f"{value / scale:.4g} {unit}"
    return f"{value:.4g} ns"


def render_results(results: dict[str, dict[str, Any]]) -> str:
    lines = ["| Benchmark | Source | Point | Samples |", "|---|---|---:|---:|"]
    for name, entry in sorted(results.items()):
        lines.append(f"| `{name}` | {entry['source']} | {_fmt_ns(entry['point_ns'])} | {len(entry['samples_ns'])} |")
    return "\n".join(lines) + "\n"


def render_comparison(result: dict[str, Any]) -> str:
    lines = ["| Benchmark | Baseline | Candidate | Speedup | 95% interval | Verdict |", "|---|---:|---:|---:|---|---|"]
    for row in result["rows"]:
        interval = row["interval_95"]
        interval_s = f"[{interval['lower']:.4f}, {interval['upper']:.4f}]" if interval else "-"
        speedup = f"{row['speedup']:.4f}x" if row["speedup"] else "-"
        lines.append(f"| `{row['name']}` | {_fmt_ns(row['baseline_ns'])} | {_fmt_ns(row['candidate_ns'])} | "
                     f"{speedup} | {interval_s} | `{row['verdict']}` |")
    if result["geomean_speedup"]:
        lines.append(f"\nGeometric-mean speedup over {len(result['rows'])} benchmarks: "
                     f"{result['geomean_speedup']:.4f}x")
    for key, label in (("only_in_baseline", "Only in baseline"), ("only_in_candidate", "Only in candidate")):
        if result[key]:
            lines.append(f"{label}: " + ", ".join(f"`{n}`" for n in result[key]))
    lines.append(f"\n{result['caveat']}")
    return "\n".join(lines) + "\n"
