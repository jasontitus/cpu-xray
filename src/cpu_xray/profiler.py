"""Native hardware-counter wrapper, empirical memory-latency calibrator, and palindromic ABBA benchmark harness."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import time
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


def build_cpu_runner(out_bin: Path | None = None, *, deadline: float | None = None) -> Path:
    """Compile `native/cpu_runner.c` with Clang/GCC on first use and cache the binary."""
    target = out_bin or (_get_cache_root() / "bin" / "cpu_runner")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_mtime >= RUNNER_SRC.stat().st_mtime:
        return target

    cc = shutil.which("clang") or shutil.which("cc") or "/usr/bin/clang"
    timeout = 30.0 if deadline is None else min(30.0, deadline - time.monotonic())
    if timeout <= 0:
        raise subprocess.TimeoutExpired([cc], 0)
    subprocess.run(
        [cc, "-O2", "-Wall", "-Wextra", str(RUNNER_SRC), "-o", str(target)],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return target


def query_host_status(*, deadline: float | None = None) -> dict[str, Any]:
    """Query host topology and load, optionally sharing an absolute monotonic deadline with setup."""
    try:
        runner = build_cpu_runner() if deadline is None else build_cpu_runner(deadline=deadline)
        timeout = 10.0 if deadline is None else min(10.0, deadline - time.monotonic())
        if timeout <= 0:
            raise subprocess.TimeoutExpired([str(runner), "host-info"], 0)
        proc = subprocess.run([str(runner), "host-info"], capture_output=True, text=True, check=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return {"ok": False, "error_kind": "TIMEOUT", "error": str(exc),
                "quiet_for_timing": False, "pmu_counters_available": False}
    info = json.loads(proc.stdout)
    p_cores = max(1, int(info.get("p_cores") or 1))
    load1 = info.get("loadavg_1m")
    info["quiet_for_timing"] = (
        isinstance(load1, (int, float)) and math.isfinite(load1)
        and 0 <= load1 < max(3.5, p_cores * 0.55)
    )
    return info


def run_memory_hierarchy_probe(max_kb: int = 65536) -> dict[str, Any]:
    """Measure live L1D -> L2 -> SLC/L3 -> DRAM pointer-chase latency, MLP=8 speedup, and streaming GB/s."""
    try:
        runner = build_cpu_runner()
        proc = subprocess.run(
            [str(runner), "mem-ladder", str(max_kb)],
            capture_output=True, text=True, check=True, timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        return {"ok": False, "error_kind": "TIMEOUT", "error": str(exc), "ladder": []}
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
    pcore_cycle_share: float | None
    energy_mj: float | None
    peak_rss_mb: float
    pmu_ok: bool = False
    residency_known: bool = False
    timed_out: bool = False
    error: str | None = None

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
    min_pcore_share: float | None
    noise_cv_pct: float
    verdict: str               # Includes EXEC_FAILED / EXEC_TIMEOUT; neither is acceptance evidence.
    warnings: list[str] = field(default_factory=list)
    samples: list[ExecSample] = field(default_factory=list)
    pmu_ok: bool = False
    residency_known: bool = False
    quiet_for_timing: bool = False
    fixed_work: bool = False
    controls: list[ABBAResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def accepts_optimization(result: ABBAResult | None, *, parity_passed: bool) -> bool:
    """Single fail-closed gate for applying the selected, correctness-checked candidate."""
    return bool(
        parity_passed is True
        and result is not None
        and result.ok
        and result.fixed_work
        and result.verdict == "VERIFIED_FASTER"
        and result.pmu_ok
        and result.residency_known
        and result.min_pcore_share is not None
        and 0.90 <= result.min_pcore_share <= 1.0
        and 0.0 <= result.noise_cv_pct <= 8.0
        and result.quiet_for_timing
    )


def _exec_runner(cmd: list[str], timeout_s: float, *, cwd: str | Path | None = None,
                 env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Own and clean the workload group on completion, timeout, or interruption."""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True, cwd=cwd, env=env) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The owned process group has already exited.
            # Do not drain pipes here: a detached descendant can retain them
            # after leaving our group. Reap only the runner; __exit__ closes pipes.
            proc.wait()
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def exec_with_counters(
    argv: list[str],
    *,
    label: str = "run",
    cwd: str | Path | None = None,
    stdout_path: str | Path | None = None,
    timeout_s: float = 60.0,
) -> ExecSample:
    """Execute `argv` once under `cpu_runner exec` and return hardware PMU counters."""
    try:
        runner = build_cpu_runner()
        cmd = [str(runner), "exec"]
        if cwd is not None:
            cmd.extend(["--cwd", str(cwd)])
        if stdout_path is not None:
            cmd.extend(["--stdout", str(stdout_path)])
        cmd.append("--")
        cmd.extend(argv)
        proc = _exec_runner(cmd, timeout_s)
    except subprocess.TimeoutExpired as exc:
        return ExecSample(
            label=label, exit_code=124, wall_ms=0.0, cycles=0, instructions=0,
            ipc=0.0, pcore_cycle_share=None, energy_mj=None, peak_rss_mb=0.0,
            timed_out=True, error=str(exc),
        )
    if not proc.stdout.strip():
        return ExecSample(
            label=label,
            exit_code=proc.returncode or 1,
            wall_ms=0.0,
            cycles=0,
            instructions=0,
            ipc=0.0,
            pcore_cycle_share=None,
            energy_mj=None,
            peak_rss_mb=0.0,
        )
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    return ExecSample(
        label=label,
        exit_code=int(raw.get("exit_code", proc.returncode)) or (
            proc.returncode or (1 if raw.get("ok") is not True else 0)
        ),
        wall_ms=float(raw.get("wall_ns", 0)) / 1e6,
        cycles=int(raw.get("cycles", 0)),
        instructions=int(raw.get("instructions", 0)),
        ipc=round(float(raw.get("ipc", 0.0)), 3),
        pcore_cycle_share=(float(raw["pcore_cycle_share"])
                           if raw.get("residency_known") is True and raw.get("pcore_cycle_share") is not None else None),
        energy_mj=(round(float(raw["energy_nj"]) / 1e6, 3)
                   if raw.get("energy_valid") is True and raw.get("energy_nj") is not None else None),
        peak_rss_mb=round(float(raw.get("peak_phys_footprint_bytes", 0)) / (1024.0 * 1024.0), 2),
        pmu_ok=raw.get("pmu_ok") is True,
        residency_known=raw.get("residency_known") is True,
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
    fixed_work: bool = False,
    wait_quiet_s: float = 0.0,
    control: bool = False,
) -> ABBAResult:
    """Compare directly executed binaries; fixed_work attests equal iteration/input work, not equal time."""
    if not math.isfinite(wait_quiet_s) or wait_quiet_s < 0:
        raise ValueError("wait_quiet_s must be finite and nonnegative")
    if control and not fixed_work:
        raise ValueError("A/A controls require --fixed-work")
    rounds = max(1, int(rounds))
    warnings: list[str] = []
    controls: list[ABBAResult] = []

    def failed(samples: list[ExecSample], completed_rounds: int, warning: str,
               verdict: str = "EXEC_FAILED") -> ABBAResult:
        return ABBAResult(
            ok=False, rounds=completed_rounds, baseline_label=baseline_label,
            candidate_label=candidate_label, baseline_median_ms=0.0,
            candidate_median_ms=0.0, wall_speedup=0.0, cycle_reduction_ratio=0.0,
            instruction_ratio_cand_over_base=0.0, baseline_ipc=0.0, candidate_ipc=0.0,
            min_pcore_share=None, noise_cv_pct=0.0,
            verdict="EXEC_TIMEOUT" if any(s.timed_out for s in samples) else verdict,
            warnings=warnings + [warning], samples=samples, fixed_work=fixed_work,
            controls=controls,
        )

    deadline = time.monotonic() + wait_quiet_s
    host = query_host_status(deadline=deadline) if wait_quiet_s else query_host_status()
    if wait_quiet_s:
        consecutive = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return failed([], 0, "No three consecutive quiet host observations before the deadline "
                              f"(last_loadavg_1m={host.get('loadavg_1m')}, "
                              f"quiet_for_timing={host.get('quiet_for_timing')})", "QUIET_WAIT_TIMEOUT")
            if host.get("ok") is False:
                break
            consecutive = consecutive + 1 if host.get("quiet_for_timing") is True else 0
            if consecutive == 3:
                break
            time.sleep(min(1.0, remaining))
            if time.monotonic() < deadline:
                host = query_host_status(deadline=deadline)
    if host.get("ok") is False:
        return failed([], 0, host.get("error", "Host status unavailable"), "HOST_STATUS_UNAVAILABLE")
    if host.get("quiet_for_timing") is not True:
        warnings.append(f"HIGH_HOST_LOAD(loadavg_1m={host.get('loadavg_1m')})")

    def run_control(phase: str) -> bool:
        result = run_abba_comparison(
            baseline_argv, baseline_argv, rounds=rounds, warmup=warmup, cwd=cwd,
            baseline_label=f"{phase}_baseline_A", candidate_label=f"{phase}_baseline_B",
            fixed_work=True, timeout_s=timeout_s,
        )
        controls.append(result)
        passed = (
            result.ok and result.pmu_ok and result.residency_known
            and result.quiet_for_timing and result.min_pcore_share is not None
            and result.min_pcore_share >= 0.90 and result.noise_cv_pct <= 5.0
            and 0.98 <= result.wall_speedup <= 1.02
            and 0.98 <= result.cycle_reduction_ratio <= 1.02
        )
        if not passed:
            warnings.append(f"AA_CONTROL_FAILED({phase}, verdict={result.verdict}, "
                            f"wall={result.wall_speedup}, cycles={result.cycle_reduction_ratio}, "
                            f"cv={result.noise_cv_pct:.2f}%)")
        return passed

    if control and not run_control("before"):
        return failed([], 0, "Candidate was not measured: baseline A/A control failed", "CONTROL_FAILED")

    if warmup:
        warmups: list[ExecSample] = []
        for label, argv in ((baseline_label, baseline_argv), (candidate_label, candidate_argv)):
            sample = exec_with_counters(argv, label=f"{label}_warmup", cwd=cwd, timeout_s=timeout_s)
            warmups.append(sample)
            if sample.exit_code != 0:
                return failed(warmups, 0, f"{sample.label}: {sample.error or f'exited with code {sample.exit_code}'}")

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
                return failed(samples, r + 1, f"{lbl}: {s.error or f'exited with code {s.exit_code}'}")
            bucket.append(s)

    b_ms = statistics.median(s.wall_ms for s in base_samples)
    c_ms = statistics.median(s.wall_ms for s in cand_samples)
    b_cyc = statistics.median(s.cycles for s in base_samples)
    c_cyc = statistics.median(s.cycles for s in cand_samples)
    b_ins = statistics.median(s.instructions for s in base_samples)
    c_ins = statistics.median(s.instructions for s in cand_samples)
    b_ipc = statistics.median(s.ipc for s in base_samples)
    c_ipc = statistics.median(s.ipc for s in cand_samples)
    pmu_ok = all(s.pmu_ok and s.cycles > 0 and s.instructions > 0 for s in samples)
    residency_known = all(
        s.residency_known and s.pcore_cycle_share is not None and 0 <= s.pcore_cycle_share <= 1
        for s in samples
    )
    min_pcore = min(s.pcore_cycle_share for s in samples) if residency_known else None
    # Check both ends of the timing window; a quiet startup alone is insufficient.
    end_host = query_host_status()
    quiet = host.get("quiet_for_timing") is True and end_host.get("quiet_for_timing") is True
    if end_host.get("ok") is False:
        warnings.append(f"HOST_STATUS_UNAVAILABLE: {end_host.get('error', 'unavailable')}")

    def _cv_pct(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        mean = statistics.mean(vals)
        return (statistics.stdev(vals) / mean * 100.0) if mean > 0 else 0.0

    cv_pct = max(
        _cv_pct([s.wall_ms for s in base_samples]),
        _cv_pct([s.wall_ms for s in cand_samples]),
        _cv_pct([s.cycles for s in base_samples]),
        _cv_pct([s.cycles for s in cand_samples]),
    )
    wall_speedup = (b_ms / c_ms) if c_ms > 0 else 0.0
    cyc_speedup = (b_cyc / c_cyc) if pmu_ok else 0.0
    ins_ratio = (c_ins / b_ins) if pmu_ok else 0.0

    if min_pcore is not None and min_pcore < 0.90:
        warnings.append(f"ECORE_RESIDENCY_CONTAMINATION(min_pcore_share={min_pcore:.3f})")
    if cv_pct > 5.0:
        warnings.append(f"HIGH_RUN_VARIANCE(cv={cv_pct:.2f}%)")
    if b_cyc > 0 and c_cyc > 0 and math.fabs(wall_speedup - cyc_speedup) > 0.08 * max(1.0, wall_speedup):
        warnings.append(f"FREQUENCY_OR_IO_DRIFT(wall={wall_speedup:.3f}x_vs_cycles={cyc_speedup:.3f}x)")

    eff_speedup = cyc_speedup
    if not fixed_work:
        verdict = "FIXED_WORK_UNCONFIRMED"
        warnings.append("Equal fixed work must be confirmed; fixed-duration workloads are not comparable.")
    elif not pmu_ok or not residency_known:
        verdict = "HARDWARE_EVIDENCE_UNAVAILABLE"
    elif not quiet or min_pcore < 0.90 or cv_pct > 8.0:
        verdict = "NOISY_OR_ECORE_DRIFT"
    elif eff_speedup >= min_meaningful_speedup and wall_speedup >= 1.01:
        verdict = "VERIFIED_FASTER"
    elif eff_speedup <= (1.0 / min_meaningful_speedup):
        verdict = "REGRESSION"
    else:
        verdict = "NEAR_PARITY"

    result = ABBAResult(
        ok=True,
        rounds=rounds,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_median_ms=round(b_ms, 3),
        candidate_median_ms=round(c_ms, 3),
        wall_speedup=wall_speedup,
        cycle_reduction_ratio=cyc_speedup,
        instruction_ratio_cand_over_base=round(ins_ratio, 4),
        baseline_ipc=round(b_ipc, 3),
        candidate_ipc=round(c_ipc, 3),
        min_pcore_share=min_pcore,
        noise_cv_pct=cv_pct,
        verdict=verdict,
        warnings=warnings,
        samples=samples,
        pmu_ok=pmu_ok,
        residency_known=residency_known,
        quiet_for_timing=quiet,
        fixed_work=fixed_work,
        controls=controls,
    )
    if control and not run_control("after"):
        result.ok = False
        result.verdict = "CONTROL_FAILED"
    return result
