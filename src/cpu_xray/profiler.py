"""Native hardware-counter wrapper, empirical memory-latency calibrator, and palindromic ABBA benchmark harness."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from typing import Any

HERE = Path(__file__).resolve().parent
RUNNER_SRC = HERE / "native" / "cpu_runner.c"


def _get_cache_root() -> Path:
    env_dir = os.environ.get("CPU_XRAY_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    # Prefer /tmp fallback if ~/.cache is restricted inside sandboxes
    home_cache = Path.home() / ".cache" / "cpu_xray"
    try:
        home_cache.mkdir(parents=True, exist_ok=True)
        probe = home_cache / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return home_cache
    except OSError:
        tmp_cache = Path("/tmp") / f"cpu_xray_{os.getuid()}"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        return tmp_cache


def build_cpu_runner(out_bin: Path | None = None) -> Path:
    """Compile `native/cpu_runner.c` with Clang/GCC on first use and cache the binary."""
    target = out_bin or (_get_cache_root() / "bin" / "cpu_runner")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_mtime >= RUNNER_SRC.stat().st_mtime:
        return target

    cc = shutil.which("clang") or shutil.which("cc") or "/usr/bin/clang"
    subprocess.run(
        [cc, "-O2", "-Wall", "-Wextra", str(RUNNER_SRC), "-o", str(target)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return target


def query_host_status() -> dict[str, Any]:
    """Query live host CPU topology, cache sizes, load average, and PMU counter support."""
    runner = build_cpu_runner()
    proc = subprocess.run([str(runner), "host-info"], capture_output=True, text=True, check=True, timeout=10)
    info = json.loads(proc.stdout)
    p_cores = max(1, int(info.get("p_cores") or 1))
    load1 = float(info.get("loadavg_1m") or 0.0)
    info["quiet_for_timing"] = load1 < max(3.5, p_cores * 0.55)
    return info


def run_memory_hierarchy_probe(max_kb: int = 65536) -> dict[str, Any]:
    """Measure live L1D -> L2 -> SLC/L3 -> DRAM pointer-chase latency, MLP=8 speedup, and streaming GB/s."""
    runner = build_cpu_runner()
    proc = subprocess.run(
        [str(runner), "mem-ladder", str(max_kb)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(proc.stdout)
    ladder = data.get("ladder") or []
    # Annotate inferred latency transitions (cliffs > 1.75x previous tier)
    prev_ns = None
    for row in ladder:
        ns = float(row.get("ns_per_load") or 0.0)
        if prev_ns and prev_ns > 0.05 and ns / prev_ns >= 1.75:
            row["latency_cliff_ratio"] = round(ns / prev_ns, 2)
        prev_ns = ns
    return data


@dataclass
class ExecSample:
    label: str
    exit_code: int
    wall_ms: float
    cycles: int
    instructions: int
    ipc: float
    pcore_cycle_share: float
    energy_mj: float
    peak_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ABBAResult:
    ok: bool
    rounds: int
    baseline_label: str
    candidate_label: str
    baseline_median_ms: float
    candidate_median_ms: float
    wall_speedup: float
    cycle_reduction_ratio: float
    instruction_ratio_cand_over_base: float
    baseline_ipc: float
    candidate_ipc: float
    min_pcore_share: float
    noise_cv_pct: float
    verdict: str               # "VERIFIED_FASTER", "NEAR_PARITY", "REGRESSION", "NOISY_OR_ECORE_DRIFT", "EXEC_FAILED"
    warnings: list[str] = field(default_factory=list)
    samples: list[ExecSample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def exec_with_counters(
    argv: list[str],
    *,
    label: str = "run",
    cwd: str | Path | None = None,
    stdout_path: str | Path | None = None,
    timeout_s: float = 60.0,
) -> ExecSample:
    """Execute `argv` once under `cpu_runner exec` and return hardware PMU counters."""
    runner = build_cpu_runner()
    cmd = [str(runner), "exec"]
    if cwd is not None:
        cmd.extend(["--cwd", str(cwd)])
    if stdout_path is not None:
        cmd.extend(["--stdout", str(stdout_path)])
    cmd.append("--")
    cmd.extend(argv)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if not proc.stdout.strip():
        return ExecSample(
            label=label,
            exit_code=proc.returncode or 1,
            wall_ms=0.0,
            cycles=0,
            instructions=0,
            ipc=0.0,
            pcore_cycle_share=0.0,
            energy_mj=0.0,
            peak_rss_mb=0.0,
        )
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    return ExecSample(
        label=label,
        exit_code=int(raw.get("exit_code", proc.returncode)),
        wall_ms=round(float(raw.get("wall_ns", 0)) / 1e6, 3),
        cycles=int(raw.get("cycles", 0)),
        instructions=int(raw.get("instructions", 0)),
        ipc=round(float(raw.get("ipc", 0.0)), 3),
        pcore_cycle_share=round(float(raw.get("pcore_cycle_share", 1.0)), 4),
        energy_mj=round(float(raw.get("energy_nj", 0)) / 1e6, 3),
        peak_rss_mb=round(float(raw.get("peak_phys_footprint_bytes", 0)) / (1024.0 * 1024.0), 2),
    )


def run_abba_comparison(
    baseline_argv: list[str],
    candidate_argv: list[str],
    *,
    rounds: int = 3,
    warmup: bool = True,
    cwd: str | Path | None = None,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    min_meaningful_speedup: float = 1.02,
    timeout_s: float = 60.0,
) -> ABBAResult:
    """Run palindromic `A-B-B-A` process pairs with hardware cycle/IPC/P-core telemetry."""
    rounds = max(1, int(rounds))
    warnings: list[str] = []

    host = query_host_status()
    if not host.get("quiet_for_timing", True):
        warnings.append(f"HIGH_HOST_LOAD(loadavg_1m={host.get('loadavg_1m')})")

    if warmup:
        w_a = exec_with_counters(baseline_argv, label=f"{baseline_label}_warmup", cwd=cwd, timeout_s=timeout_s)
        w_b = exec_with_counters(candidate_argv, label=f"{candidate_label}_warmup", cwd=cwd, timeout_s=timeout_s)
        if w_a.exit_code != 0 or w_b.exit_code != 0:
            return ABBAResult(
                ok=False,
                rounds=0,
                baseline_label=baseline_label,
                candidate_label=candidate_label,
                baseline_median_ms=0.0,
                candidate_median_ms=0.0,
                wall_speedup=0.0,
                cycle_reduction_ratio=0.0,
                instruction_ratio_cand_over_base=0.0,
                baseline_ipc=0.0,
                candidate_ipc=0.0,
                min_pcore_share=0.0,
                noise_cv_pct=0.0,
                verdict="EXEC_FAILED",
                warnings=[f"Warmup failed: base_rc={w_a.exit_code}, cand_rc={w_b.exit_code}"],
                samples=[w_a, w_b],
            )

    samples: list[ExecSample] = []
    base_samples: list[ExecSample] = []
    cand_samples: list[ExecSample] = []

    for r in range(rounds):
        order = (
            [(baseline_label, baseline_argv, base_samples),
             (candidate_label, candidate_argv, cand_samples),
             (candidate_label, candidate_argv, cand_samples),
             (baseline_label, baseline_argv, base_samples)]
            if r % 2 == 0
            else
            [(candidate_label, candidate_argv, cand_samples),
             (baseline_label, baseline_argv, base_samples),
             (baseline_label, baseline_argv, base_samples),
             (candidate_label, candidate_argv, cand_samples)]
        )
        for lbl, argv, bucket in order:
            s = exec_with_counters(argv, label=lbl, cwd=cwd, timeout_s=timeout_s)
            samples.append(s)
            if s.exit_code != 0:
                return ABBAResult(
                    ok=False,
                    rounds=r + 1,
                    baseline_label=baseline_label,
                    candidate_label=candidate_label,
                    baseline_median_ms=0.0,
                    candidate_median_ms=0.0,
                    wall_speedup=0.0,
                    cycle_reduction_ratio=0.0,
                    instruction_ratio_cand_over_base=0.0,
                    baseline_ipc=0.0,
                    candidate_ipc=0.0,
                    min_pcore_share=0.0,
                    noise_cv_pct=0.0,
                    verdict="EXEC_FAILED",
                    warnings=[f"{lbl} exited with code {s.exit_code}"],
                    samples=samples,
                )
            bucket.append(s)

    b_ms = statistics.median(s.wall_ms for s in base_samples)
    c_ms = statistics.median(s.wall_ms for s in cand_samples)
    b_cyc = statistics.median(s.cycles for s in base_samples)
    c_cyc = statistics.median(s.cycles for s in cand_samples)
    b_ins = statistics.median(s.instructions for s in base_samples)
    c_ins = statistics.median(s.instructions for s in cand_samples)
    b_ipc = statistics.median(s.ipc for s in base_samples)
    c_ipc = statistics.median(s.ipc for s in cand_samples)
    min_pcore = min(s.pcore_cycle_share for s in samples)

    def _cv_pct(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        mean = statistics.mean(vals)
        return (statistics.stdev(vals) / mean * 100.0) if mean > 0 else 0.0

    cv_pct = max(_cv_pct([s.wall_ms for s in base_samples]), _cv_pct([s.wall_ms for s in cand_samples]))
    wall_speedup = (b_ms / c_ms) if c_ms > 0 else 0.0
    cyc_speedup = (b_cyc / c_cyc) if c_cyc > 0 else wall_speedup
    ins_ratio = (c_ins / b_ins) if b_ins > 0 else 1.0

    if min_pcore < 0.90:
        warnings.append(f"ECORE_RESIDENCY_CONTAMINATION(min_pcore_share={min_pcore:.3f})")
    if cv_pct > 5.0:
        warnings.append(f"HIGH_RUN_VARIANCE(cv={cv_pct:.2f}%)")
    if b_cyc > 0 and c_cyc > 0 and math.fabs(wall_speedup - cyc_speedup) > 0.08 * max(1.0, wall_speedup):
        warnings.append(f"FREQUENCY_OR_IO_DRIFT(wall={wall_speedup:.3f}x_vs_cycles={cyc_speedup:.3f}x)")

    eff_speedup = cyc_speedup if (b_cyc > 0 and c_cyc > 0) else wall_speedup
    if min_pcore < 0.85 or (cv_pct > 8.0 and math.fabs(eff_speedup - 1.0) < 0.08):
        verdict = "NOISY_OR_ECORE_DRIFT"
    elif eff_speedup >= min_meaningful_speedup and wall_speedup >= 1.01:
        verdict = "VERIFIED_FASTER"
    elif eff_speedup <= (1.0 / min_meaningful_speedup):
        verdict = "REGRESSION"
    else:
        verdict = "NEAR_PARITY"

    return ABBAResult(
        ok=True,
        rounds=rounds,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_median_ms=round(b_ms, 3),
        candidate_median_ms=round(c_ms, 3),
        wall_speedup=round(wall_speedup, 4),
        cycle_reduction_ratio=round(cyc_speedup, 4),
        instruction_ratio_cand_over_base=round(ins_ratio, 4),
        baseline_ipc=round(b_ipc, 3),
        candidate_ipc=round(c_ipc, 3),
        min_pcore_share=round(min_pcore, 4),
        noise_cv_pct=round(cv_pct, 2),
        verdict=verdict,
        warnings=warnings,
        samples=samples,
    )
