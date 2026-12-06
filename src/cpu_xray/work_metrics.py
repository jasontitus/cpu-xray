"""Work denominators and explicit-region diagnostics, never acceptance substitutes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import tempfile
from typing import Any

from .profiler import exec_with_counters


def validate_work(work: Any) -> dict[str, int]:
    if not isinstance(work, dict) or set(work) != {"bytes_per_operation", "operations"}:
        raise ValueError("work requires bytes_per_operation and operations")
    for name, minimum in (("bytes_per_operation", 0), ("operations", 1)):
        if type(work[name]) is not int or not minimum <= work[name] <= 2**64 - 1:
            raise ValueError(f"Invalid work.{name}")
    return dict(work)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {name}")
    return value


def normalize_sample(sample: dict, work: dict) -> dict:
    work = validate_work(work)
    operations = work["operations"]
    total_bytes = operations * work["bytes_per_operation"]
    wall_ns = _number(sample.get("wall_ms"), "wall_ms") * 1e6
    valid = sample.get("exit_code") == 0 and sample.get("timed_out", False) is False
    pmu = valid and sample.get("pmu_ok") is True
    cycles = _number(sample.get("cycles"), "cycles", positive=True) if pmu else None
    instructions = _number(sample.get("instructions"), "instructions", positive=True) if pmu else None
    result = {"valid": valid, "bytes": total_bytes, "operations": operations,
              "bytes_per_operation": work["bytes_per_operation"]}
    for name, value in (("ns", wall_ns if valid else None), ("cycles", cycles), ("instructions", instructions)):
        result[f"{name}_per_operation"] = value / operations if value is not None else None
        result[f"{name}_per_byte"] = value / total_bytes if value is not None and total_bytes else None
    return result


def normalize_comparison(measurement: dict, work: dict) -> dict:
    """Normalize actual process samples; preserve setup rather than subtract guesses."""
    work = validate_work(work)
    samples = measurement.get("samples", [])
    result = {"scope": "whole_process", "work": work, "roles": {},
              "limitations": ["Work counts are caller attestations, not inferred from counters.",
                              "Whole-process counters include startup, setup, verification and teardown.",
                              "Normalized metrics do not change acceptance or paired uncertainty gates."]}
    for role in ("baseline", "candidate"):
        label = measurement.get(f"{role}_label", role)
        normalized = [normalize_sample(sample, work) for sample in samples if sample.get("label") == label]
        metrics = {}
        for name in ("ns_per_operation", "cycles_per_operation", "instructions_per_operation",
                     "ns_per_byte", "cycles_per_byte", "instructions_per_byte"):
            values = [sample[name] for sample in normalized]
            metrics[name] = statistics.median(values) if values and all(value is not None for value in values) else None
        result["roles"][role] = {"samples": normalized, "median": metrics}
    return result


def parse_regions(stdout: str) -> list[dict]:
    regions = []
    for line in stdout.splitlines():
        if not line.startswith('{"cpu_xray_region":'):
            continue
        item = json.loads(line)
        if type(item.get("cpu_xray_region")) is not int or item["cpu_xray_region"] != 1:
            raise ValueError("Unsupported region record")
        work = validate_work({"bytes_per_operation": item.get("bytes_per_operation"), "operations": item.get("operations")})
        wall_ns = _number(item.get("wall_ns"), "region.wall_ns", positive=True)
        if type(item.get("pmu_ok")) is not bool:
            raise ValueError("region.pmu_ok must be boolean")
        if not item["pmu_ok"] and (item.get("cycles") is not None or item.get("instructions") is not None):
            raise ValueError("Unavailable region counters must be null")
        sample = {"wall_ms": wall_ns / 1e6, "exit_code": 0, "pmu_ok": item["pmu_ok"],
                  "cycles": item.get("cycles"), "instructions": item.get("instructions")}
        regions.append({"raw": item, "normalized": normalize_sample(sample, work)})
    if not regions:
        raise ValueError("No cpu_xray_region records; instrument the workload with cpu_xray_region.h")
    return regions


def measure_regions(command: list[str], *, cwd: str | Path | None = None, timeout_s: float = 60) -> dict:
    if not command:
        raise ValueError("Region measurement requires a direct workload command")
    _number(timeout_s, "timeout", positive=True)
    with tempfile.TemporaryDirectory(prefix="cpu-xray-regions-") as directory:
        output = Path(directory) / "stdout"
        process = exec_with_counters(command, cwd=cwd, stdout_path=output, timeout_s=timeout_s)
        if process.exit_code != 0 or process.timed_out:
            return {"available": False, "unavailable_reason": "Workload failed or timed out", "process": process.to_dict(), "regions": []}
        regions = parse_regions(output.read_text())
    return {"available": True, "mode": "explicit_regions", "command": command,
            "process": process.to_dict(), "regions": regions,
            "limitations": ["Diagnostic run, not controlled optimization acceptance.",
                            "Region boundaries are workload-supplied; counters include all process threads.",
                            "Boundary counter reads perturb execution and include measurement overhead.",
                            "macOS supplies region process counters when available; other platforms report wall time only."]}
