"""Native hardware-counter wrapper, empirical memory-latency calibrator, and palindromic ABBA benchmark harness."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import stat
import statistics
import subprocess
import sys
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
    # Key the cached binary by source content, not mtime: an installed package can
    # carry an older source mtime than a stale cached runner lacking new options.
    source_tag = hashlib.sha256(RUNNER_SRC.read_bytes()).hexdigest()[:12]
    target = out_bin or (_get_cache_root() / "bin" / f"cpu_runner-{source_tag}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and (out_bin is None or target.stat().st_mtime >= RUNNER_SRC.stat().st_mtime):
        return target

    cc = shutil.which("clang") or shutil.which("cc") or "/usr/bin/clang"
    timeout = 30.0 if deadline is None else min(30.0, deadline - time.monotonic())
    if timeout <= 0:
        raise subprocess.TimeoutExpired([cc], 0)
    # Build to a private name and rename, so concurrent first uses never execute
    # a partially written binary.
    staging = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        subprocess.run(
            [cc, "-O2", "-Wall", "-Wextra", str(RUNNER_SRC), "-o", str(staging)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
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
    # Linux perf_event task-clock (scheduled CPU time of the workload and all of
    # its threads/descendants). Software counter: available without a PMU, but it
    # measures CPU time, not cycles, so it never satisfies hardware gates.
    task_clock_ms: float | None = None
    user_ms: float | None = None
    sys_ms: float | None = None
    counter_source: str = ""
    pinned_cpus: str | None = None
    # wait4 rusage of the workload and its reaped descendants (None when unavailable).
    minor_faults: int | None = None
    major_faults: int | None = None
    voluntary_ctx_switches: int | None = None
    involuntary_ctx_switches: int | None = None
    stdin_redirected: bool = False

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
    uncertainty: dict[str, Any] = field(default_factory=dict)
    # Secondary, explicitly non-hardware evidence (Linux task-clock CPU time).
    # It is reported for PMU-less hosts such as most VMs; it never changes
    # `verdict` or the acceptance gate, which require hardware cycles.
    cpu_time_evidence: dict[str, Any] = field(default_factory=dict)
    pinned_cpus: str | None = None

    def compute_uncertainty(self) -> dict[str, Any]:
        """Refresh paired-round diagnostics without changing the existing acceptance gates.

        Each alternating ABBA/BAAB block contributes log(gmean(A) / gmean(B)).
        A percentile bootstrap resamples whole rounds, using the same round draws
        for wall time and cycles: 10,000 draws, local Random(0), linearly interpolated
        2.5/97.5 percentiles in log space, then exponentiation. At least five complete
        rounds are required; no incomplete or malformed block is silently dropped.

        These are marginal, approximate intervals, not simultaneous coverage or
        proof of causality. They assume independent, representative rounds; ABBA
        pairing does not remove serial dependence or arbitrary within-round drift.
        Five rounds provide particularly weak tail information, and a degenerate
        interval only reflects observed variation. Candidate selection requires
        separate confirmation; these intervals have no multiple-selection correction.
        """
        self.uncertainty = _paired_round_uncertainty(self)
        if self.uncertainty["wall"] is None and self.uncertainty["cycles"] is None:
            return self.uncertainty
        limitations = (
            "PAIRED_UNCERTAINTY: Approximate 95% marginal bootstrap intervals; small "
            "samples have weak tail coverage, and zero observed spread is not certainty.",
            "PAIRED_UNCERTAINTY: Assumes independent representative rounds; pairing "
            "does not eliminate serial dependence or arbitrary within-round drift.",
            "PAIRED_UNCERTAINTY: No multiple-selection correction; selecting among "
            "candidates requires a separate confirmation run and existing acceptance gates.",
        )
        self.warnings.extend(warning for warning in limitations if warning not in self.warnings)
        return self.uncertainty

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


def _positive_finite(value: Any) -> bool:
    return (
        type(value) in (int, float) and value > 0
        and (type(value) is int or math.isfinite(value))
    )


def _log_ratio(numerator: int | float, denominator: int | float) -> float:
    # Dividing first preserves small relative differences that disappear when
    # subtracting rounded logs of large counters. Fall back to log differences
    # when the quotient overflows or loses precision in the subnormal range.
    try:
        ratio = numerator / denominator
    except OverflowError:
        pass
    else:
        if sys.float_info.min <= ratio <= sys.float_info.max:
            return math.log(ratio)
    return math.log(numerator) - math.log(denominator)


def _paired_round_uncertainty(result: ABBAResult) -> dict[str, Any]:
    count = len(result.samples) // 4
    diagnostic: dict[str, Any] = {
        "method": "paired_round_percentile_bootstrap",
        "confidence_level": 0.95,
        "rounds": count,
        "available": False,
        "reason": None,
        "wall": None,
        "cycles": None,
    }
    if (len(result.samples) % 4 or type(result.rounds) is not int
            or result.rounds != count):
        diagnostic["reason"] = "Incomplete blocks or round count does not match the recorded samples."
        return diagnostic
    if result.ok is not True:
        diagnostic["reason"] = "Comparison did not complete successfully."
        return diagnostic
    if count < 5:
        diagnostic["reason"] = "At least 5 complete paired rounds are required."
        return diagnostic
    for index, sample in enumerate(result.samples):
        baseline = (index % 4 in (0, 3)) == (index // 4 % 2 == 0)
        expected_label = result.baseline_label if baseline else result.candidate_label
        if (not isinstance(sample, ExecSample) or sample.label != expected_label
                or sample.exit_code != 0 or sample.timed_out or sample.error):
            diagnostic["reason"] = "Invalid sample execution or sample order is not alternating ABBA/BAAB."
            return diagnostic

    reasons: list[str] = []
    logs: dict[str, list[float]] = {}
    for metric, attribute in (("wall", "wall_ms"), ("cycles", "cycles")):
        if metric == "cycles" and (
            result.pmu_ok is not True or any(sample.pmu_ok is not True for sample in result.samples)
        ):
            reasons.append("cycles: PMU evidence is unavailable.")
            continue
        if any(not _positive_finite(getattr(sample, attribute, None)) for sample in result.samples):
            reasons.append(f"{metric}: all samples must be finite positive numbers.")
            continue
        if metric == "cycles" and any(
            not _positive_finite(sample.instructions) for sample in result.samples
        ):
            reasons.append("cycles: invalid PMU instruction samples.")
            continue
        round_logs = []
        for start in range(0, len(result.samples), 4):
            outer, inner = (0, 3), (1, 2)
            baseline, candidate = (outer, inner) if start // 4 % 2 == 0 else (inner, outer)
            round_logs.append(math.fsum(
                _log_ratio(getattr(result.samples[start + a], attribute),
                           getattr(result.samples[start + b], attribute))
                for a, b in zip(baseline, candidate)
            ) / 2)
        logs[metric] = round_logs

    if logs:
        rng = random.Random(0)
        bootstraps: dict[str, list[float]] = {metric: [] for metric in logs}
        for _ in range(10000):
            indices = [int(rng.random() * count) for _ in range(count)]
            for metric, values in logs.items():
                bootstraps[metric].append(math.fsum(values[index] for index in indices) / count)
        for metric, values in logs.items():
            draws = bootstraps[metric]
            draws.sort()

            def percentile(fraction: float) -> float:
                position = fraction * (len(draws) - 1)
                low = int(position)
                return draws[low] + (draws[low + 1] - draws[low]) * (position - low)

            try:
                interval = {
                    "ratio": math.exp(math.fsum(values) / count),
                    "lower": math.exp(percentile(0.025)),
                    "upper": math.exp(percentile(0.975)),
                }
            except OverflowError:
                reasons.append(f"{metric}: ratio or interval is not representable as a finite positive number.")
                continue
            if not all(_positive_finite(value) for value in interval.values()):
                reasons.append(f"{metric}: ratio or interval is not representable as a finite positive number.")
                continue
            diagnostic[metric] = interval
    diagnostic["available"] = diagnostic["wall"] is not None and diagnostic["cycles"] is not None
    diagnostic["reason"] = " ".join(reasons) or None
    return diagnostic


def uncertainty_supports_gain(result: ABBAResult) -> bool:
    """Additional evidence gate, never a substitute for accepts_optimization or confirmation."""
    diagnostic = result.uncertainty
    if (result.ok is not True or result.pmu_ok is not True or not isinstance(diagnostic, dict)
            or diagnostic.get("available") is not True
            or diagnostic.get("method") != "paired_round_percentile_bootstrap"
            or diagnostic.get("confidence_level") != 0.95
            or type(diagnostic.get("rounds")) is not int
            or diagnostic["rounds"] < 5 or diagnostic["rounds"] != result.rounds):
        return False
    for metric in ("wall", "cycles"):
        interval = diagnostic.get(metric)
        if not isinstance(interval, dict):
            return False
        if not all(_positive_finite(interval.get(key)) for key in ("ratio", "lower", "upper")):
            return False
        if not 1 < interval["lower"] <= interval["ratio"] <= interval["upper"]:
            return False
    return True


def _exec_runner(cmd: list[str], timeout_s: float, *, cwd: str | Path | None = None,
                 env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Own and clean the workload group on completion, timeout, or interruption."""
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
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


def normalize_cpu_list(value: int | str | list[int] | None) -> str | None:
    """Canonical sorted CPU list ("2,3,5") from an index, list, or "2,3"/"2-5" text."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("pin_cpu must be a nonnegative CPU index or list")
    cpus: set[int] = set()
    if isinstance(value, int):
        cpus.add(value)
    elif isinstance(value, (list, tuple)):
        if not value or any(type(item) is not int for item in value):
            raise ValueError("pin_cpu list must contain CPU indices")
        cpus.update(value)
    elif isinstance(value, str):
        for part in value.split(","):
            low, sep, high = part.strip().partition("-")
            if not low.isdigit() or (sep and not high.isdigit()):
                raise ValueError(f"Invalid CPU list {value!r}; expected e.g. 2, 2,3 or 2-3")
            first, last = int(low), int(high) if sep else int(low)
            if last < first:
                raise ValueError(f"Invalid CPU range {part!r}")
            cpus.update(range(first, last + 1))
    else:
        raise ValueError("pin_cpu must be a nonnegative CPU index or list")
    if any(cpu < 0 or cpu > 65535 for cpu in cpus):
        raise ValueError("pin_cpu entries must be between 0 and 65535")
    return ",".join(str(cpu) for cpu in sorted(cpus))

def safe_unlink_regular(path: str | Path) -> None:
    """Unlink ``path`` ONLY if ``lstat`` proves it is a regular non-symlink file (TOCTOU-safe)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        return



def exec_with_counters(
    argv: list[str],
    *,
    label: str = "run",
    cwd: str | Path | None = None,
    stdout_path: str | Path | None = None,
    timeout_s: float = 60.0,
    pin_cpu: int | str | list[int] | None = None,
    env: dict[str, str] | None = None,
    clean_outputs: list[Path] | None = None,
    stdin_path: str | Path | None = None,
) -> ExecSample:
    """Execute `argv` once under `cpu_runner exec` and return hardware PMU counters.

    `stdin_path` redirects the workload's standard input from a regular file
    (opened without following a final symlink); otherwise stdin is /dev/null.

    `pin_cpu` binds the workload (and its descendants) to a logical CPU set
    (`2`, `"2,3"`, `"2-3"` or `[2, 3]`) with sched_setaffinity on Linux; it is
    rejected on other platforms. Pin a set, not one CPU, when the workload has
    helper threads: one CPU serializes them and distorts timing.
    """
    pin_cpu = normalize_cpu_list(pin_cpu)
    if clean_outputs:
        for out_p in clean_outputs:
            safe_unlink_regular(out_p)
    try:
        runner = build_cpu_runner()
        cmd = [str(runner), "exec"]
        if cwd is not None:
            cmd.extend(["--cwd", str(cwd)])
        if stdout_path is not None:
            cmd.extend(["--stdout", str(stdout_path)])
        if stdin_path is not None:
            cmd.extend(["--stdin", str(Path(stdin_path).absolute())])
        if pin_cpu is not None:
            cmd.extend(["--pin-cpu", str(pin_cpu)])
        cmd.append("--")
        cmd.extend(argv)
        proc = _exec_runner(cmd, timeout_s, env=env)
    except subprocess.TimeoutExpired as exc:
        return ExecSample(
            label=label, exit_code=124, wall_ms=0.0, cycles=0, instructions=0,
            ipc=0.0, pcore_cycle_share=None, energy_mj=None, peak_rss_mb=0.0,
            timed_out=True, error=str(exc),
        )
    if not proc.stdout.strip():
        detail = proc.stderr.strip()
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
            error=detail or None,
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
        task_clock_ms=(float(raw["task_clock_ns"]) / 1e6
                       if isinstance(raw.get("task_clock_ns"), (int, float)) and raw["task_clock_ns"] > 0 else None),
        user_ms=float(raw["user_ns"]) / 1e6 if isinstance(raw.get("user_ns"), (int, float)) else None,
        sys_ms=float(raw["sys_ns"]) / 1e6 if isinstance(raw.get("sys_ns"), (int, float)) else None,
        counter_source=str(raw.get("counter_source") or ("proc_pid_rusage" if raw.get("pmu_ok") is True else "none")),
        pinned_cpus=(raw["pinned_cpus"] if isinstance(raw.get("pinned_cpus"), str) and raw["pinned_cpus"] else None),
        minor_faults=_rusage_int(raw, "minflt"),
        major_faults=_rusage_int(raw, "majflt"),
        voluntary_ctx_switches=_rusage_int(raw, "nvcsw"),
        involuntary_ctx_switches=_rusage_int(raw, "nivcsw"),
        stdin_redirected=raw.get("stdin_redirected") is True,
    )


def _rusage_int(raw: dict[str, Any], key: str) -> int | None:
    value = raw.get(key)
    if raw.get("rusage_valid") is not True or type(value) is not int or value < 0:
        return None
    return value


def _cpu_time_evidence(base: list[ExecSample], cand: list[ExecSample], *, fixed_work: bool,
                       min_meaningful_speedup: float) -> dict[str, Any]:
    """Summarize task-clock CPU time when every sample carries it.

    This is secondary evidence for hosts that expose no PMU (common in VMs). It
    is CPU time, not cycles: frequency changes, SMT contention and hypervisor
    steal time are not separated from code effects. Its verdict is advisory and
    never feeds `verdict` or `accepts_optimization`.
    """
    samples = [*base, *cand]
    if not base or not cand or any(s.task_clock_ms is None or s.task_clock_ms <= 0 for s in samples):
        return {"available": False, "reason": "task-clock CPU time is unavailable for at least one sample"}

    def cv(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = statistics.mean(values)
        return statistics.stdev(values) / mean * 100.0 if mean > 0 else 0.0

    b = statistics.median(s.task_clock_ms for s in base)
    c = statistics.median(s.task_clock_ms for s in cand)
    speedup = b / c if c > 0 else 0.0
    noise = max(cv([s.task_clock_ms for s in base]), cv([s.task_clock_ms for s in cand]))
    log_ratios = []
    # Same block pairing as the hardware uncertainty: each round has two of each.
    for index in range(0, min(len(base), len(cand)) - 1, 2):
        pair_b = base[index:index + 2]
        pair_c = cand[index:index + 2]
        if len(pair_b) == 2 and len(pair_c) == 2:
            gb = math.sqrt(pair_b[0].task_clock_ms * pair_b[1].task_clock_ms)
            gc = math.sqrt(pair_c[0].task_clock_ms * pair_c[1].task_clock_ms)
            log_ratios.append(math.log(gb / gc))
    interval = None
    if len(log_ratios) >= 5:
        rng = random.Random(0)
        draws = sorted(
            statistics.mean(rng.choice(log_ratios) for _ in log_ratios) for _ in range(10_000)
        )
        lo = draws[int(0.025 * (len(draws) - 1))]
        hi = draws[int(0.975 * (len(draws) - 1))]
        interval = {"lower": math.exp(lo), "upper": math.exp(hi), "method": "paired_round_percentile_bootstrap"}
    # The paired interval already absorbs drift shared by a round, so when it is
    # available it decides: a high pooled CV must not hide an effect whose whole
    # interval clears the threshold (or a regression whose interval is far below
    # parity). Without an interval, fall back to the point estimate behind a
    # coarse CV gate.
    if not fixed_work:
        verdict, basis = "FIXED_WORK_UNCONFIRMED", "none"
    elif interval is not None:
        basis = "paired_interval"
        if interval["lower"] >= min_meaningful_speedup:
            verdict = "CPU_TIME_FASTER"
        elif interval["upper"] <= 1.0 / min_meaningful_speedup:
            verdict = "CPU_TIME_REGRESSION"
        elif interval["lower"] >= 1.0 / min_meaningful_speedup and interval["upper"] <= min_meaningful_speedup:
            verdict = "CPU_TIME_NEAR_PARITY"
        elif interval["upper"] < 1.0:
            # Resolved as slower, but by less than the meaningful threshold (or
            # straddling it). Reporting this as noise would hide a real result.
            verdict = "CPU_TIME_SLOWER"
        elif interval["lower"] > 1.0:
            # Resolved as faster, but the bound does not clear the threshold.
            verdict = "CPU_TIME_SMALL_GAIN"
        else:
            verdict = "CPU_TIME_NOISY"
    else:
        basis = "point_estimate"
        if noise > 8.0:
            verdict = "CPU_TIME_NOISY"
        elif speedup >= min_meaningful_speedup:
            verdict = "CPU_TIME_FASTER"
        elif speedup <= 1.0 / min_meaningful_speedup:
            verdict = "CPU_TIME_REGRESSION"
        else:
            verdict = "CPU_TIME_NEAR_PARITY"
    return {
        "available": True,
        "metric": "task_clock_ms",
        "baseline_median_ms": round(b, 3),
        "candidate_median_ms": round(c, 3),
        "cpu_time_speedup": speedup,
        "noise_cv_pct": noise,
        "speedup_95pct_interval": interval,
        "verdict": verdict,
        "verdict_basis": basis,
        "advisory_only": True,
        "limitations": [
            "Software task-clock CPU time, not hardware cycles; frequency, SMT and hypervisor steal are not separated.",
            "Advisory evidence only: it does not change the hardware verdict or acceptance gate.",
        ],
    }


_CPU_TIME_MEANING = {
    "CPU_TIME_FASTER": "faster; the interval clears the meaningful threshold",
    "CPU_TIME_SMALL_GAIN": "faster, but by less than the meaningful threshold",
    "CPU_TIME_NEAR_PARITY": "no meaningful difference (interval inside the parity band)",
    "CPU_TIME_SLOWER": "slower, resolved; magnitude below the regression threshold",
    "CPU_TIME_REGRESSION": "slower by more than the regression threshold",
    "CPU_TIME_NOISY": "unresolved: the interval spans parity and the threshold",
    "CPU_TIME_WITHIN_CONTROL_NOISE": "the effect is smaller than the drift seen between identical runs (A/A)",
    "CPU_TIME_CONTROL_FAILED": "identical runs (A/A) differed; this host cannot resolve the effect",
    "CPU_TIME_CONTROL_INCONCLUSIVE": "A/A control had too few rounds for an interval",
    "FIXED_WORK_UNCONFIRMED": "equal fixed work was not attested",
}


def _sig(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}g}" if isinstance(value, (int, float)) and math.isfinite(value) else "n/a"


def describe_cpu_time_evidence(evidence: dict[str, Any] | None) -> str | None:
    """One readable line for briefs: ratio, interval, A/A resolution, verdict and meaning."""
    if not isinstance(evidence, dict) or not evidence.get("available"):
        return None
    parts = [f"CPU-time speedup {_sig(evidence.get('cpu_time_speedup'))}x"]
    interval = evidence.get("speedup_95pct_interval")
    if isinstance(interval, dict):
        parts.append(f"95% interval [{_sig(interval.get('lower'))}, {_sig(interval.get('upper'))}]")
    controls = evidence.get("aa_controls") or {}
    resolutions = [c.get("resolution") for c in controls.values() if isinstance(c, dict) and c.get("resolution")]
    if resolutions:
        parts.append(f"A/A resolution ±{100 * max(resolutions):.2g}%")
    verdict = str(evidence.get("verdict"))
    meaning = _CPU_TIME_MEANING.get(verdict)
    parts.append(f"verdict `{verdict}`" + (f" ({meaning})" if meaning else ""))
    return ", ".join(parts)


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
    pin_cpu: int | str | list[int] | None = None,
    env: dict[str, str] | None = None,
    clean_outputs: list[Path] | None = None,
) -> ABBAResult:
    """Compare directly executed binaries; fixed_work attests equal iteration/input work, not equal time."""
    if not math.isfinite(wait_quiet_s) or wait_quiet_s < 0:
        raise ValueError("wait_quiet_s must be finite and nonnegative")
    if control and not fixed_work:
        raise ValueError("A/A controls require --fixed-work")
    pin_cpu = normalize_cpu_list(pin_cpu)
    rounds = max(1, int(rounds))
    warnings: list[str] = []
    controls: list[ABBAResult] = []

    def failed(samples: list[ExecSample], completed_rounds: int, warning: str,
               verdict: str = "EXEC_FAILED") -> ABBAResult:
        result = ABBAResult(
            ok=False, rounds=completed_rounds, baseline_label=baseline_label,
            candidate_label=candidate_label, baseline_median_ms=0.0,
            candidate_median_ms=0.0, wall_speedup=0.0, cycle_reduction_ratio=0.0,
            instruction_ratio_cand_over_base=0.0, baseline_ipc=0.0, candidate_ipc=0.0,
            min_pcore_share=None, noise_cv_pct=0.0,
            verdict="EXEC_TIMEOUT" if any(s.timed_out for s in samples) else verdict,
            warnings=warnings + [warning], samples=samples, fixed_work=fixed_work,
            controls=controls,
        )
        result.compute_uncertainty()
        return result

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

    cpu_controls: dict[str, dict[str, Any]] = {}

    def run_control(phase: str) -> bool:
        result = run_abba_comparison(
            baseline_argv, baseline_argv, rounds=rounds, warmup=warmup, cwd=cwd,
            baseline_label=f"{phase}_baseline_A", candidate_label=f"{phase}_baseline_B",
            fixed_work=True, timeout_s=timeout_s, pin_cpu=pin_cpu, env=env,
            clean_outputs=clean_outputs,
        )
        controls.append(result)
        passed = (
            result.ok and result.pmu_ok and result.residency_known
            and result.quiet_for_timing and result.min_pcore_share is not None
            and result.min_pcore_share >= 0.90 and result.noise_cv_pct <= 5.0
            and 0.98 <= result.wall_speedup <= 1.02
            and 0.98 <= result.cycle_reduction_ratio <= 1.02
        )
        if not passed and result.ok and not result.pmu_ok and (result.cpu_time_evidence or {}).get("available"):
            # No PMU (typical VM): the hardware A/A can never pass, but neither
            # can the hardware verdict accept the candidate. Judge the A/A on
            # its advisory CPU-time interval instead and keep measuring, so the
            # candidate's CPU-time evidence carries a control result.
            # The A/A passes when its paired interval contains 1.0 (no
            # systematic bias between identical runs); its half-width is the
            # resolution a candidate effect has to exceed. Without an interval
            # (fewer than 5 rounds) the control is inconclusive, not failed.
            evidence = result.cpu_time_evidence or {}
            interval = evidence.get("speedup_95pct_interval") if evidence.get("available") else None
            cpu_passed = None if not interval else interval["lower"] <= 1.0 <= interval["upper"]
            cpu_controls[phase] = {
                "passed": cpu_passed, "cpu_time_speedup": evidence.get("cpu_time_speedup"),
                "speedup_95pct_interval": interval,
                "resolution": max(interval["upper"] - 1.0, 1.0 - interval["lower"]) if interval else None,
            }
            outcome = ("inconclusive: a paired interval needs at least 5 rounds" if cpu_passed is None
                       else "passed" if cpu_passed else "failed")
            warnings.append(f"AA_CONTROL_HARDWARE_UNAVAILABLE({phase}): no hardware counters; the A/A control "
                            f"was judged on advisory CPU time only ({outcome}).")
            return True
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
            sample = exec_with_counters(argv, label=f"{label}_warmup", cwd=cwd, timeout_s=timeout_s,
                                        pin_cpu=pin_cpu, env=env, clean_outputs=clean_outputs)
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
            s = exec_with_counters(argv, label=lbl, cwd=cwd, timeout_s=timeout_s,
                                   pin_cpu=pin_cpu, env=env, clean_outputs=clean_outputs)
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
        cpu_time_evidence=_cpu_time_evidence(base_samples, cand_samples, fixed_work=fixed_work,
                                             min_meaningful_speedup=min_meaningful_speedup),
        pinned_cpus=normalize_cpu_list(pin_cpu),
    )
    if control and not run_control("after"):
        result.ok = False
        result.verdict = "CONTROL_FAILED"
    if cpu_controls and result.pmu_ok:
        # A CPU-time-only control cannot validate a hardware verdict.
        result.ok = False
        result.verdict = "CONTROL_FAILED"
        result.warnings.append("AA_CONTROL_HARDWARE_UNAVAILABLE: hardware counters appeared after a CPU-time-only "
                               "A/A control; the hardware verdict is not validated.")
    if cpu_controls and result.cpu_time_evidence.get("available"):
        result.cpu_time_evidence["aa_controls"] = cpu_controls
        outcomes = [item["passed"] for item in cpu_controls.values()]
        if False in outcomes:
            result.cpu_time_evidence["verdict"] = "CPU_TIME_CONTROL_FAILED"
        elif None in outcomes:
            result.cpu_time_evidence["verdict"] = "CPU_TIME_CONTROL_INCONCLUSIVE"
            result.warnings.append("CPU_TIME_CONTROL_INCONCLUSIVE: the A/A control had too few rounds for a paired "
                                   "interval; rerun with --rounds 5 or more.")
        else:
            interval = result.cpu_time_evidence.get("speedup_95pct_interval")
            resolution = max((item["resolution"] or 0.0) for item in cpu_controls.values())
            # An effect has to clear the A/A's own spread: identical runs
            # already drifted by `resolution`, so a bound inside it is not
            # distinguishable from that drift.
            verdict = result.cpu_time_evidence["verdict"]
            if interval and ((verdict in ("CPU_TIME_FASTER", "CPU_TIME_SMALL_GAIN")
                              and interval["lower"] < 1.0 + resolution)
                             or (verdict in ("CPU_TIME_REGRESSION", "CPU_TIME_SLOWER")
                                 and interval["upper"] > 1.0 - resolution)):
                result.cpu_time_evidence["verdict"] = "CPU_TIME_WITHIN_CONTROL_NOISE"
    result.compute_uncertainty()
    return result
