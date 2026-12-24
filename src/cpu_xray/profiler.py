"""Native hardware-counter wrapper, empirical memory-latency calibrator, and palindromic ABBA benchmark harness."""
from __future__ import annotations

from contextlib import contextmanager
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
import tempfile
import time
from typing import Any

from .stats import t_interval_on_logs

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




def _find_apple_gpu_lock_script() -> Path | None:
    env_sh = os.environ.get("GPU_LOCK_SH")
    candidates = [Path(env_sh).expanduser()] if env_sh else []
    home = Path.home()
    candidates.extend([
        home / ".sushi" / "gpu-lock.sh",
        home / "experiments" / "sushi" / "scripts" / "gpu-lock.sh",
    ])
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def inspect_apple_unified_contention(*, gpu_busy_threshold_pct: float = 35.0) -> dict[str, Any]:
    """Detect active Metal GPU / unified-memory bandwidth contention on Apple Silicon Macs.

    On Apple Silicon, an active LLM engine (`Sushi`, `mlx-serve`) or `metal-xray` benchmark often
    uses ~1 CPU thread (`loadavg_1m ~ 1.0`) while saturating 200-800 GB/s of shared LPDDR5 unified
    memory bandwidth and package thermal headroom, skewing CPU SIMD/cache timings by 15-40%.
    """
    if sys.platform != "darwin":
        return {"applicable": False, "contended": False}
    if os.environ.get("CPU_XRAY_IGNORE_GPU_CONTENTION") == "1":
        return {"applicable": True, "contended": False, "ignored_by_env": True}

    home = Path.home()
    quiet_file = home / ".sushi" / "runs" / "QUIET"
    quiet_marker: str | None = None
    try:
        if quiet_file.exists():
            quiet_marker = str(quiet_file)
    except OSError:
        pass

    lock_holder: str | None = None
    lock_sh = _find_apple_gpu_lock_script()
    if lock_sh is not None and not os.environ.get("INKLING_GPU_LOCK_HELD"):
        try:
            st = subprocess.run(
                ["/bin/bash", str(lock_sh), "status"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            lines = [ln.strip() for ln in (st.stdout or "").splitlines() if ln.strip()]
            if lines:
                first_low = lines[0].lower()
                if not any(tok in first_low for tok in ("free", "unlocked", "idle", "no lock", "none")):
                    toks = lines[0].split()
                    if toks and toks[0].lower() not in ("status:", "free", "unlocked"):
                        lock_holder = toks[0]
        except (OSError, subprocess.SubprocessError):
            pass

    gpu_util_pct: float | None = None
    ioreg_bin = shutil.which("ioreg") or ("/usr/sbin/ioreg" if Path("/usr/sbin/ioreg").is_file() else None)
    if ioreg_bin:
        try:
            ir = subprocess.run(
                [ioreg_bin, "-r", "-d", "1", "-c", "IOAccelerator"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=2.5,
            )
            if ir.returncode == 0 and ir.stdout:
                import re
                matches = re.findall(r'"Device Utilization %"\s*=\s*(\d+)', ir.stdout)
                if matches:
                    gpu_util_pct = float(max(int(v) for v in matches))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    gpu_busy = gpu_util_pct is not None and gpu_util_pct >= float(gpu_busy_threshold_pct)
    reasons: list[str] = []
    if quiet_marker:
        reasons.append(f"QUIET marker present ({quiet_marker})")
    if lock_holder:
        reasons.append(f"gpu-lock held by {lock_holder}")
    if gpu_busy:
        reasons.append(f"Metal GPU utilization {gpu_util_pct:.0f}% >= {gpu_busy_threshold_pct:.0f}%")

    return {
        "applicable": True,
        "contended": bool(reasons),
        "quiet_marker": quiet_marker,
        "gpu_lock_holder": lock_holder,
        "gpu_utilization_pct": gpu_util_pct,
        "gpu_busy": gpu_busy,
        "reason": "; ".join(reasons) if reasons else None,
    }


def query_host_status(*, deadline: float | None = None, check_gpu_contention: bool = True) -> dict[str, Any]:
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
    cpu_quiet = (
        isinstance(load1, (int, float)) and math.isfinite(load1)
        and 0 <= load1 < max(3.5, p_cores * 0.55)
    )
    gpu_cont = inspect_apple_unified_contention() if check_gpu_contention else {"applicable": False, "contended": False}
    if gpu_cont.get("applicable"):
        info["unified_memory_gpu_contention"] = gpu_cont
    info["quiet_for_timing"] = bool(cpu_quiet and not gpu_cont.get("contended"))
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
    batch: int = 1
    output_mismatch: bool = False
    failed_member_index: int | None = None
    child_cpu_ms: float = 0.0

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
    # Share of all host CPU time stolen by the hypervisor during the timed rounds
    # (/proc/stat), invisible to loadavg. None where unavailable.
    host_steal_fraction: float | None = None
    # The (stolen, busy) clock ticks behind that share, so parts of a run can be pooled.
    host_steal_ticks: tuple[int, int] | None = None
    batch: int = 1
    stdin_path: str | None = None
    # Sequential-stopping record when max_rounds is set; acceptance then also
    # requires its Bonferroni-corrected decision to be "gain".
    sequential: dict[str, Any] | None = None
    hardware_gate: dict[str, Any] = field(default_factory=dict)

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


CPU_TIME_TIER_MIN_ROUNDS = 6
# Steal up to this share of busy CPU time costs nothing. Above it the required
# bound rises (see steal_bar_factor) up to CPU_TIME_TIER_MAX_STEAL, where the
# host is rejected outright.
CPU_TIME_TIER_FREE_STEAL = 0.02
CPU_TIME_TIER_MAX_STEAL = 0.10


def steal_bar_factor(steal: float | None) -> float:
    """Factor on the required CPU-time bound for hypervisor steal `steal` (share of busy time).

    Worst case, all steal was charged to the baseline arm's task clock. With a
    faster candidate the baseline holds at least half the timed CPU time, so its
    time is inflated by at most about 2 * steal. Steal below the free share is
    absorbed as before (the old hard cap); the factor is continuous there.
    Caveat: steal is the share of busy time summed over all vCPUs, so steal
    concentrated on the benchmark's vCPU while others are busy can exceed this.
    """
    if steal is None:
        return 1.0
    return 1.0 + 2.0 * max(0.0, steal - CPU_TIME_TIER_FREE_STEAL)
# Sanity cap only: the candidate must already clear 1 + A/A resolution, so a
# noisy A/A raises the bar instead of vetoing. Above this the host is unusable.
CPU_TIME_TIER_MAX_AA_RESOLUTION = 0.25


def _cpu_tier_common(result: ABBAResult | None, *, hunt_saw_pmu: bool) -> tuple[list[str], dict[str, Any]]:
    """Checks shared by the CPU-time acceptance and non-regression gates."""
    reasons: list[str] = []
    info: dict[str, Any] = {}
    if result is None or not result.ok:
        cause = f": {result.warnings[-1]}" if result is not None and result.warnings else ""
        return [f"measurement did not complete{cause}"], info
    if not result.fixed_work:
        reasons.append("equal fixed work was not attested")
    if hunt_saw_pmu or result.pmu_ok or any(sample.pmu_ok for sample in result.samples):
        reasons.append("hardware counters are available on this host; the hardware gate applies")
    evidence = result.cpu_time_evidence or {}
    controls = evidence.get("aa_controls") or {}
    if set(controls) != {"before", "after"}:
        reasons.append("both before and after A/A controls are required")
    for phase, control in controls.items():
        if control.get("pmu_seen"):
            reasons.append(f"hardware counters appeared in the {phase} A/A control")
        # A/A drift is absorbed into the bar the candidate must clear (resolution
        # below); it only vetoes when the host is too unstable to be useful.
        # "Interval contains 1.0" is not used as a veto: with many rounds any tiny
        # drift fails it, and two such tests reject ~10% of clean hosts.
        resolution = control.get("t_resolution")
        if resolution is None:
            reasons.append(f"{phase} A/A control has no Student-t interval")
        elif ((control.get("t_interval") or {}).get("rounds") or 0) < CPU_TIME_TIER_MIN_ROUNDS:
            reasons.append(f"{phase} A/A control needs at least {CPU_TIME_TIER_MIN_ROUNDS} rounds")
        elif resolution > CPU_TIME_TIER_MAX_AA_RESOLUTION:
            reasons.append(f"{phase} A/A drift ±{100 * resolution:.1f}% exceeds "
                           f"±{100 * CPU_TIME_TIER_MAX_AA_RESOLUTION:.0f}%: host too unstable")
        steal = control.get("host_steal_fraction")
        if steal is None or steal > CPU_TIME_TIER_MAX_STEAL:
            reasons.append(f"{phase} A/A control steal share unavailable or above "
                           f"{100 * CPU_TIME_TIER_MAX_STEAL:.0f}%")
    if not result.quiet_for_timing:
        reasons.append("host was not quiet at the start and end of timing")
    if result.host_steal_fraction is None:
        reasons.append("hypervisor steal share is unavailable (/proc/stat)")
    elif result.host_steal_fraction > CPU_TIME_TIER_MAX_STEAL:
        reasons.append(f"hypervisor steal {100 * result.host_steal_fraction:.2f}% exceeds "
                       f"{100 * CPU_TIME_TIER_MAX_STEAL:.0f}%")
    info["steal"] = result.host_steal_fraction if result is not None else None
    info["steal_factor"] = steal_bar_factor(info["steal"])
    if result.rounds < CPU_TIME_TIER_MIN_ROUNDS:
        reasons.append(f"at least {CPU_TIME_TIER_MIN_ROUNDS} complete rounds are required")
    base = [s for i, s in enumerate(result.samples) if (i % 4 in (0, 3)) == (i // 4 % 2 == 0)]
    cand = [s for i, s in enumerate(result.samples) if (i % 4 in (0, 3)) != (i // 4 % 2 == 0)]
    level = 0.95
    if result.sequential and result.sequential.get("enabled"):
        level = float(result.sequential.get("per_look_confidence") or 0.95)
    for metric, attribute in (("cpu_time", "task_clock_ms"), ("wall", "wall_ms")):
        logs = round_log_ratios(base, cand, attribute)
        info[metric] = t_interval_on_logs(logs, level) if len(logs) == result.rounds else None
        if info[metric] is None:
            reasons.append(f"{metric}: no complete paired Student-t interval")
    resolutions = [c.get("t_resolution") for c in controls.values()]
    info["aa_resolution"] = max(resolutions) if resolutions and all(r is not None for r in resolutions) else None
    info["confidence"] = level
    return reasons, info


def _cpu_control_veto(phase: str, control: dict[str, Any]) -> str | None:
    """Why this A/A control, once complete, alone rules out a CPU-time acceptance, or None."""
    resolution, steal = control.get("t_resolution"), control.get("host_steal_fraction")
    if resolution is not None and resolution > CPU_TIME_TIER_MAX_AA_RESOLUTION:
        return (f"{phase} A/A drift ±{100 * resolution:.1f}% exceeds "
                f"±{100 * CPU_TIME_TIER_MAX_AA_RESOLUTION:.0f}%: host too unstable")
    if steal is not None and steal > CPU_TIME_TIER_MAX_STEAL:
        return (f"hypervisor steal {100 * steal:.1f}% during the {phase} A/A control exceeds "
                f"{100 * CPU_TIME_TIER_MAX_STEAL:.0f}%")
    return None


def cpu_time_tier_gate(result: ABBAResult | None, *, hunt_saw_pmu: bool,
                       threshold: float = 1.02) -> dict[str, Any]:
    """Acceptance on CPU time for hosts without a hardware PMU (opt-in; weaker than hardware).

    Requires: no hardware counters anywhere (hunt, samples, controls); both A/A
    controls with Student-t resolution <= 25% (it raises the bar); quiet host and hypervisor steal
    <= 10%; >= 6 rounds; CPU-time interval lower bound >= max(threshold, 1 + A/A
    resolution) times steal_bar_factor (1 at <= 2% steal); and a wall-time co-gate (interval lower bound > 1, paired
    estimate >= 1.01), so a candidate that sleeps, blocks or uses fewer threads
    cannot pass on CPU time alone. After sequential stopping, the intervals use
    the Bonferroni-corrected level and the sequential decision must be "gain".
    """
    reasons, info = _cpu_tier_common(result, hunt_saw_pmu=hunt_saw_pmu)
    cpu, wall, resolution = info.get("cpu_time"), info.get("wall"), info.get("aa_resolution")
    required = max(threshold, 1.0 + (resolution or 0.0)) * info.get("steal_factor", 1.0)
    if resolution is None and "both before and after A/A controls are required" not in reasons:
        reasons.append("A/A resolution is unavailable")
    if cpu and cpu["lower"] < required:
        reasons.append(f"CPU-time lower bound {cpu['lower']:.4f} < required {required:.4f}")
    if wall and (wall["lower"] <= 1.0 or wall["ratio"] < 1.01):
        reasons.append(f"wall-time co-gate failed (paired {wall['ratio']:.4f}, lower bound {wall['lower']:.4f})")
    if result is not None and result.sequential and result.sequential.get("enabled") \
            and result.sequential.get("decision") != "gain":
        reasons.append("sequential stopping did not reach a corrected gain decision")
    return {"tier": "cpu_time", "passed": not reasons, "required_lower_bound": required,
            "reasons": reasons, **info}


def cpu_time_nonregression_gate(result: ABBAResult | None, *, hunt_saw_pmu: bool,
                                min_ratio: float) -> dict[str, Any]:
    """Held-out non-regression on CPU time: CPU and wall interval lower bounds >= min_ratio."""
    reasons, info = _cpu_tier_common(result, hunt_saw_pmu=hunt_saw_pmu)
    # Steal could hide a regression of up to ~2x its excess; scale the floor, but never above 1.0
    # (a neutral held-out case must stay passable on a noisy host).
    floor = min(max(min_ratio, 1.0), min_ratio * info.get("steal_factor", 1.0))
    for metric in ("cpu_time", "wall"):
        interval = info.get(metric)
        if interval and interval["lower"] < floor:
            reasons.append(f"{metric} lower bound {interval['lower']:.4f} < {floor:.4f}")
    return {"tier": "cpu_time", "passed": not reasons, "min_ratio": floor, "reasons": reasons, **info}


def accepts_optimization(result: ABBAResult | None, *, parity_passed: bool) -> bool:
    """Check the hardware result. Uncontrolled runs are point-estimate screens only."""
    gate = getattr(result, "hardware_gate", None)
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
        and math.isfinite(result.noise_cv_pct) and result.noise_cv_pct >= 0
        and (gate.get("passed") is True if gate else result.noise_cv_pct <= 8.0)
        and result.quiet_for_timing
    )


def accepts_autotune_winner(result: ABBAResult | None, *, parity_passed: bool) -> bool:
    """Never expose or apply code from an uncontrolled point-estimate screen."""
    return bool(accepts_optimization(result, parity_passed=parity_passed)
                and result.rounds >= 5 and len(result.controls) == 2
                and result.hardware_gate.get("passed") is True)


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
    """Additional evidence gate, never a substitute for accepts_optimization or confirmation.

    After sequential stopping the uncorrected 95% interval was looked at
    repeatedly, so the corrected sequential decision must also be a gain.
    """
    if result.sequential and result.sequential.get("enabled") and result.sequential.get("decision") != "gain":
        return False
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
                 env: dict[str, str] | None = None, text: bool = True) -> subprocess.CompletedProcess:
    """Own and clean the workload group on completion, timeout, or interruption."""
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=text, start_new_session=True, cwd=cwd, env=env) as proc:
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
    if stdout_path is None:
        # Not /dev/null: GNU grep, for one, stops at the first match when it sees /dev/null.
        scratch = Path(tempfile.mkdtemp(prefix="cpu-xray-stdout-"))
        try:
            return exec_with_counters(argv, label=label, cwd=cwd, stdout_path=scratch / "stdout.bin",
                                      timeout_s=timeout_s, pin_cpu=pin_cpu, env=env,
                                      clean_outputs=clean_outputs, stdin_path=stdin_path)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    pin_cpu = normalize_cpu_list(pin_cpu)
    work_dir = Path(cwd) if cwd is not None else None
    if clean_outputs:
        for out_p in clean_outputs:
            p_obj = Path(out_p)
            if not p_obj.is_absolute() and work_dir is not None:
                p_obj = work_dir / p_obj
            safe_unlink_regular(p_obj)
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
        child_cpu_ms=float(raw.get("child_cpu_ns", 0)) / 1e6,
        pmu_ok=raw.get("pmu_ok") is True and not raw.get("child_cpu_ns"),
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


def _interpolated(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def round_log_ratios(base: list[ExecSample], cand: list[ExecSample], attribute: str) -> list[float]:
    """Per-round log(gmean(baseline) / gmean(candidate)); each ABBA round holds two of each.

    Rounds with a missing or non-positive value are skipped, so callers must check
    the count against the rounds they expect.
    """
    logs: list[float] = []
    for index in range(0, min(len(base), len(cand)) - 1, 2):
        pair_b, pair_c = base[index:index + 2], cand[index:index + 2]
        values = [getattr(sample, attribute, None) for sample in (*pair_b, *pair_c)]
        if len(values) != 4 or not all(_positive_finite(v) for v in values):
            continue
        logs.append((_log_ratio(values[0], values[2]) + _log_ratio(values[1], values[3])) / 2.0)
    return logs


def _hash_regular_file(path: Path) -> str | None:
    """Return SHA-256 hex digest of a regular non-symlink file, or None if missing/non-regular."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def exec_batch(
    argv: list[str],
    batch: int,
    *,
    label: str,
    expected_stdout_sha256: str | None = None,
    expected_output_files: dict[str | Path, str] | None = None,
    **kwargs: Any,
) -> ExecSample:
    """Run `argv` `batch` times back to back and aggregate them into one sample.

    Times, cycles, instructions, CPU time, energy and fault/switch counts are
    summed; peak RSS is the maximum; P-core share is cycle-weighted. Any member
    that fails, times out, or produces unexpected stdout/output-file bytes fails
    the whole sample immediately (validation runs outside the recorded process
    duration of each member). Each member gets the full `timeout_s`, so the
    batch's total time limit scales with `batch`.
    """
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    if batch == 1 and expected_stdout_sha256 is None and not expected_output_files:
        return exec_with_counters(argv, label=label, **kwargs)
    work_dir = Path(kwargs["cwd"]).absolute() if kwargs.get("cwd") is not None else None

    def _resolve_against_cwd(raw_p: str | Path) -> Path:
        p_obj = Path(raw_p)
        if not p_obj.is_absolute():
            return (work_dir / p_obj) if work_dir is not None else p_obj.absolute()
        return p_obj

    norm_expected_files = (
        {_resolve_against_cwd(p): str(sha) for p, sha in expected_output_files.items()}
        if expected_output_files else None
    )
    temp_dir: Path | None = None
    call_kwargs = dict(kwargs)
    if norm_expected_files:
        existing_clean = [_resolve_against_cwd(p) for p in (call_kwargs.get("clean_outputs") or [])]
        merged_clean = list(existing_clean)
        seen_clean = set(existing_clean)
        for exp_p in norm_expected_files:
            if exp_p not in seen_clean:
                merged_clean.append(exp_p)
                seen_clean.add(exp_p)
        call_kwargs["clean_outputs"] = merged_clean
    if expected_stdout_sha256 is not None and call_kwargs.get("stdout_path") is None:
        temp_dir = Path(tempfile.mkdtemp(prefix="cpu-xray-batch-"))
        call_kwargs["stdout_path"] = temp_dir / "stdout.bin"
    eff_stdout_path = (
        _resolve_against_cwd(call_kwargs["stdout_path"])
        if call_kwargs.get("stdout_path") is not None else None
    )
    if eff_stdout_path is not None:
        call_kwargs["stdout_path"] = eff_stdout_path
    members: list[ExecSample] = []
    try:
        for index in range(batch):
            member = exec_with_counters(argv, label=label, **call_kwargs)
            if member.exit_code != 0 or member.timed_out or member.error:
                member.failed_member_index = index + 1
                member.error = f"batch member {index + 1}/{batch}: {member.error or f'exit {member.exit_code}'}"
                return member
            if expected_stdout_sha256 is not None:
                actual_stdout_sha = _hash_regular_file(eff_stdout_path) if eff_stdout_path is not None else None
                if actual_stdout_sha != expected_stdout_sha256:
                    member.output_mismatch = True
                    member.failed_member_index = index + 1
                    member.error = (
                        f"batch member {index + 1}/{batch}: stdout of a timed run differs from the frozen baseline output"
                    )
                    return member
            if norm_expected_files:
                for out_path, exp_sha in norm_expected_files.items():
                    actual_file_sha = _hash_regular_file(out_path)
                    if actual_file_sha != exp_sha:
                        member.output_mismatch = True
                        member.failed_member_index = index + 1
                        member.error = (
                            f"batch member {index + 1}/{batch}: output file {out_path} of a timed run differs "
                            "from the frozen baseline output"
                        )
                        return member
            members.append(member)
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def total(attribute: str) -> Any:
        values = [getattr(m, attribute) for m in members]
        return None if any(v is None for v in values) else sum(values)

    cycles = sum(m.cycles for m in members)
    instructions = sum(m.instructions for m in members)
    residency_known = all(m.residency_known and m.pcore_cycle_share is not None for m in members)
    share = (sum(m.pcore_cycle_share * m.cycles for m in members) / cycles
             if residency_known and cycles > 0 else None)
    first = members[0]
    return ExecSample(
        label=label, exit_code=0, wall_ms=sum(m.wall_ms for m in members), cycles=cycles,
        instructions=instructions, ipc=round(instructions / cycles, 3) if cycles > 0 else 0.0,
        pcore_cycle_share=share, energy_mj=total("energy_mj"),
        peak_rss_mb=max(m.peak_rss_mb for m in members),
        pmu_ok=all(m.pmu_ok for m in members), residency_known=residency_known and share is not None,
        task_clock_ms=total("task_clock_ms"), user_ms=total("user_ms"), sys_ms=total("sys_ms"),
        counter_source=first.counter_source, pinned_cpus=first.pinned_cpus,
        minor_faults=total("minor_faults"), major_faults=total("major_faults"),
        voluntary_ctx_switches=total("voluntary_ctx_switches"),
        involuntary_ctx_switches=total("involuntary_ctx_switches"),
        stdin_redirected=first.stdin_redirected, batch=batch, child_cpu_ms=total("child_cpu_ms"),
    )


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
    log_ratios = round_log_ratios(base, cand, "task_clock_ms")
    interval = None
    if len(log_ratios) >= 5:
        rng = random.Random(0)
        draws = sorted(
            statistics.mean(rng.choice(log_ratios) for _ in log_ratios) for _ in range(10_000)
        )
        interval = {"lower": math.exp(_interpolated(draws, 0.025)), "upper": math.exp(_interpolated(draws, 0.975)),
                    "method": "paired_round_percentile_bootstrap"}
    paired_ratio = math.exp(math.fsum(log_ratios) / len(log_ratios)) if log_ratios else None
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
        # Geometric mean of per-round paired ratios: the estimate both intervals
        # are centred on (cpu_time_speedup is a ratio of medians).
        "paired_ratio": paired_ratio,
        "noise_cv_pct": noise,
        "speedup_95pct_interval": interval,
        # Student-t interval on the same per-round log ratios. Unlike the
        # percentile bootstrap it widens properly with few rounds; the CPU-time
        # evidence tier gates on it.
        "speedup_95pct_t_interval": t_interval_on_logs(log_ratios, 0.95) if len(log_ratios) >= 2 else None,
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
    "CPU_TIME_SMALL_GAIN": "resolved faster, but not shown to exceed the meaningful threshold",
    "CPU_TIME_NEAR_PARITY": "no meaningful difference (interval inside the parity band)",
    "CPU_TIME_SLOWER": "resolved slower, but not shown to exceed the regression threshold",
    "CPU_TIME_REGRESSION": "slower by more than the regression threshold",
    "CPU_TIME_NOISY": "unresolved: the interval spans parity and the threshold",
    "CPU_TIME_WITHIN_CONTROL_NOISE": "the effect is smaller than the drift seen between identical runs (A/A)",
    "CPU_TIME_CONTROL_FAILED": "identical runs (A/A) differed significantly; effects within that drift are unresolved",
    "CPU_TIME_STOPPED_EARLY": "the run was given up before its A/A controls could support any effect",
    "CPU_TIME_CONTROL_INCONCLUSIVE": "A/A control had too few rounds for an interval",
    "FIXED_WORK_UNCONFIRMED": "equal fixed work was not attested",
}


def _sig(value: Any, digits: int = 4) -> str:
    return f"{value:.{digits}g}" if isinstance(value, (int, float)) and math.isfinite(value) else "n/a"


def describe_cpu_time_evidence(evidence: dict[str, Any] | None) -> str | None:
    """One readable line for briefs: ratio, interval, A/A resolution, verdict and meaning."""
    if not isinstance(evidence, dict) or not evidence.get("available"):
        return None
    point = evidence.get("paired_ratio", evidence.get("cpu_time_speedup"))
    parts = [f"CPU-time speedup {_sig(point)}x"]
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


def describe_cpu_time_gate(gate: dict[str, Any] | None) -> str | None:
    """One line with the Student-t evidence the CPU-time gate actually judged."""
    if not isinstance(gate, dict):
        return None
    cpu, wall = gate.get("cpu_time"), gate.get("wall")
    level = gate.get("confidence")
    parts = [f"{'PASSED' if gate.get('passed') else 'FAILED'}"
             + (f" (Student-t, {100 * level:.3g}% intervals)" if level else "")]
    if isinstance(cpu, dict):
        parts.append(f"CPU time {_sig(cpu.get('ratio'))}x [{_sig(cpu.get('lower'))}, {_sig(cpu.get('upper'))}]")
    if gate.get("required_lower_bound") is not None:
        parts.append(f"required lower bound {_sig(gate['required_lower_bound'])}")
    elif gate.get("min_ratio") is not None:
        parts.append(f"non-regression floor {_sig(gate['min_ratio'])}")
    if gate.get("aa_resolution") is not None:
        parts.append(f"A/A drift ±{100 * gate['aa_resolution']:.2g}%")
    if (gate.get("steal_factor") or 1.0) > 1.0:
        parts.append(f"steal {100 * gate['steal']:.2g}% raised the bar x{gate['steal_factor']:.3f}")
    if isinstance(wall, dict):
        parts.append(f"wall {_sig(wall.get('ratio'))}x [{_sig(wall.get('lower'))}, {_sig(wall.get('upper'))}]")
    return ", ".join(parts)


def read_proc_stat_steal() -> tuple[int, int] | None:
    """(steal, busy) jiffies summed over all CPUs from /proc/stat; None off Linux.

    `busy` excludes idle and iowait: idle vCPUs accrue no steal, so dividing by
    all jiffies would dilute a single-threaded workload's steal by the vCPU
    count (8% on one of four vCPUs would read as 2%).
    """
    try:
        with open("/proc/stat", encoding="ascii") as handle:
            fields = handle.readline().split()
    except OSError:
        return None
    if len(fields) < 9 or fields[0] != "cpu":
        return None
    try:
        values = [int(v) for v in fields[1:9]]  # user nice system idle iowait irq softirq steal
    except ValueError:
        return None
    return values[7], sum(values) - values[3] - values[4]


def sequential_look_schedule(min_rounds: int, max_rounds: int) -> list[int]:
    """Planned interim looks: even round counts growing ~1.5x from min_rounds, ending at max_rounds.

    Even counts keep ABBA/BAAB position effects balanced. The schedule is fixed
    before measuring so the Bonferroni level can use its length.
    """
    first = min_rounds + (min_rounds % 2)
    if first > max_rounds:
        return [max_rounds]  # never run more rounds than the user's cap
    max_rounds -= max_rounds % 2
    if max_rounds <= first:
        return [first]
    looks: list[int] = []
    current = first
    while current < max_rounds:
        looks.append(current)
        nxt = int(math.ceil(current * 1.5))
        current = max(current + 2, nxt + (nxt % 2))
    looks.append(max_rounds)
    return sorted(set(looks))


def _hardware_intervals(base: list[ExecSample], cand: list[ExecSample], confidence: float = 0.95) -> dict[str, Any]:
    intervals = {}
    for name, attr in (("cycles", "cycles"), ("wall", "wall_ms")):
        logs = round_log_ratios(base, cand, attr)
        interval = t_interval_on_logs(logs, confidence) if len(logs) * 2 == len(base) == len(cand) else None
        if not interval or not all(_positive_finite(interval[key]) for key in ("lower", "upper", "ratio")):
            return {}
        intervals[name] = interval
    return intervals


def _aa_resolution(result: ABBAResult) -> float | None:
    if not result.uncertainty.get("available"):
        return None
    base, cand = [], []
    for i, sample in enumerate(result.samples):
        arm = base if (i % 4 in (0, 3)) == (i // 4 % 2 == 0) else cand
        arm.append(sample)
    intervals = _hardware_intervals(base, cand)
    return max((max(1 - v["lower"], v["upper"] - 1) for v in intervals.values()), default=None)


def _hardware_gate(result: ABBAResult, base: list[ExecSample], cand: list[ExecSample],
                   threshold: float) -> dict[str, Any]:
    """Charge the worse of both A/A windows and both metrics to the required gain."""
    confidence = (result.sequential or {}).get("per_look_confidence", 0.95)
    intervals = _hardware_intervals(base, cand, confidence)
    resolutions = [_aa_resolution(c) for c in result.controls]
    resolution = max(resolutions) if len(resolutions) == 2 and None not in resolutions else None
    required = max(threshold, 1 + (resolution or 0))
    wall_required = max(1.01, 1 + (resolution or 0))
    valid_controls = resolution is not None and resolution <= 0.25 and all(
        c.ok and c.fixed_work and c.pmu_ok and c.residency_known and c.quiet_for_timing
        and c.min_pcore_share is not None and 0.9 <= c.min_pcore_share <= 1
        for c in result.controls)
    passed = bool(valid_controls and result.ok and result.verdict == "VERIFIED_FASTER"
                  and result.uncertainty.get("available") and intervals
                  and intervals["cycles"]["lower"] >= required and intervals["wall"]["lower"] >= wall_required
                  and (not result.sequential or result.sequential["decision"] == "gain"))
    return dict(intervals, confidence=confidence, aa_resolution=resolution, controls_valid=valid_controls,
                cycles_required=required, wall_required=wall_required, passed=passed)


def _sequential_decision(base: list[ExecSample], cand: list[ExecSample], samples: list[ExecSample], *,
                         confidence: float, threshold: float, aa_resolution: float | None = None,
                         min_wall_point: float = 1.01, steal: float | None = None,
                         control_can_grow: bool = False, control_steal: float | None = None) -> dict[str, Any]:
    """Decide at one planned look using the same bars the acceptance gates use.

    With hardware counters: cycles (lower bound >= threshold) and wall time
    (lower bound > 1). Without: task-clock CPU time, whose bar is raised to
    1 + `aa_resolution` (the before-control drift, as in the CPU-time gate), and
    wall time. "gain" also needs the wall point estimates (paired ratio and
    ratio of medians) >= `min_wall_point`, as `accepts_optimization` and the
    CPU-time co-gate do; otherwise a look could stop on a "gain" the gate then
    rejects. "no_gain" stops as soon as any upper bound is below its bar,
    because acceptance is then impossible. While the before-control still grows
    with the run (`control_can_grow`), its drift, and so the bar, may yet shrink:
    "no_gain" then uses the lowest bar the run could still reach, and drift or
    hypervisor steal the gates would reject outright postpones "gain", because
    further rounds may still bring it below their limits.
    """
    pmu = all(sample.pmu_ok and sample.cycles > 0 for sample in samples)
    primary = "cycles" if pmu else "task_clock_ms"
    # Without a PMU the CPU-time gate also scales its bar for hypervisor steal; so must the look.
    bar = max(threshold, 1.0 + (aa_resolution or 0.0)) * (1 if pmu else steal_bar_factor(steal))
    metrics = {primary: bar, "wall_ms": max(min_wall_point, 1 + aa_resolution)
               if pmu and aa_resolution is not None else 1.0}
    floors = {primary: threshold, "wall_ms": min_wall_point if pmu else 1.0} if control_can_grow else metrics
    unstable = control_can_grow and (
        aa_resolution is None or aa_resolution > CPU_TIME_TIER_MAX_AA_RESOLUTION
        or not pmu and max(steal or 0.0, control_steal or 0.0) > CPU_TIME_TIER_MAX_STEAL)
    intervals: dict[str, Any] = {}
    for attribute in metrics:
        logs = round_log_ratios(base, cand, attribute)
        intervals[attribute] = t_interval_on_logs(logs, confidence) if len(logs) * 2 == len(base) else None
    wall_points = []
    if intervals.get("wall_ms"):
        wall_points.append(intervals["wall_ms"]["ratio"])
    cand_wall = statistics.median(s.wall_ms for s in cand) if cand else 0.0
    if cand_wall > 0:
        wall_points.append(statistics.median(s.wall_ms for s in base) / cand_wall)
    if any(interval is None for interval in intervals.values()):
        decision = "continue"
    elif all(intervals[m]["lower"] > t if m == "wall_ms" else intervals[m]["lower"] >= t
             for m, t in metrics.items()) and all(point >= min_wall_point for point in wall_points):
        decision = "continue" if unstable else "gain"
    elif any(intervals[m]["upper"] <= t if m == "wall_ms" else intervals[m]["upper"] < t
             for m, t in floors.items()):
        decision = "no_gain"
    else:
        decision = "continue"
    return {"primary_metric": primary, "primary_bar": bar, "intervals": intervals, "decision": decision}


@contextmanager
def suppress_macos_app_nap():
    """Hold a `caffeinate -i -w <pid>` idle assertion on macOS during multi-round ABBA benchmarks."""
    if sys.platform != "darwin" or os.environ.get("XRAY_DISABLE_CAFFEINATE") == "1":
        yield
        return
    caff = "/usr/bin/caffeinate" if os.path.isfile("/usr/bin/caffeinate") else shutil.which("caffeinate")
    if not caff:
        yield
        return
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [caff, "-i", "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        proc = None
    try:
        yield
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except BaseException:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except BaseException:
                    pass
                raise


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
    stdin_path: str | Path | None = None,
    batch: int = 1,
    max_rounds: int | None = None,
    expected_stdout_sha256: str | None = None,
    expected_output_files: dict[str | Path, str] | None = None,
    cpu_time_tier: bool = False,
    resume: ABBAResult | None = None,
) -> ABBAResult:
    """Compare directly executed binaries; fixed_work attests equal iteration/input work, not equal time.

    `batch` runs each command that many times per sample and aggregates them
    (`exec_batch`), for workloads too short to time individually. `stdin_path`
    feeds every run the same regular file. Timed runs write stdout to a scratch
    regular file, as parity runs do, so tools that behave differently on
    /dev/null (GNU grep acts like -q) perform the parity-checked work.
    `max_rounds` enables sequential stopping (see `_sequential_decision`). The
    before-control then grows in step with the run: the required gain is 1 plus
    the control's own uncertainty, so a control left at `rounds` would keep the
    bar high however many rounds the comparison gets. Growth depends only on the
    comparison continuing, never on what the control measured.
    `cpu_time_tier` says the CPU-time gate will judge the result, so the run
    ends as soon as an A/A control rules out acceptance (`_cpu_control_veto`).
    `resume` continues an earlier result of the same comparison up to `rounds`
    rounds in total; the samples of both parts form one result.
    """
    if not math.isfinite(wait_quiet_s) or wait_quiet_s < 0:
        raise ValueError("wait_quiet_s must be finite and nonnegative")
    if control and not fixed_work:
        raise ValueError("A/A controls require --fixed-work")
    pin_cpu = normalize_cpu_list(pin_cpu)
    rounds = max(1, int(rounds))
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < rounds):
        raise ValueError("max_rounds must be an integer >= rounds")
    if resume is not None and (control or max_rounds is not None or not resume.ok or resume.batch != batch
                               or resume.rounds >= rounds or len(resume.samples) != 4 * resume.rounds
                               or (resume.baseline_label, resume.candidate_label)
                               != (baseline_label, candidate_label)):
        raise ValueError("resume needs a complete, shorter, uncontrolled result of the same comparison")
    warnings: list[str] = []
    controls: list[ABBAResult] = []
    scratch = Path(tempfile.mkdtemp(prefix="cpu-xray-abba-"))
    try:
        with suppress_macos_app_nap():
            return _run_abba_comparison_inner(
                baseline_argv, candidate_argv, rounds=rounds, warmup=warmup, cwd=cwd,
                baseline_label=baseline_label, candidate_label=candidate_label,
                min_meaningful_speedup=min_meaningful_speedup, timeout_s=timeout_s, fixed_work=fixed_work,
                wait_quiet_s=wait_quiet_s, control=control, pin_cpu=pin_cpu, env=env,
                clean_outputs=clean_outputs, stdin_path=stdin_path, batch=batch, max_rounds=max_rounds,
                warnings=warnings, controls=controls, stdout_path=scratch / "stdout.bin",
                expected_stdout_sha256=expected_stdout_sha256,
                expected_output_files=expected_output_files,
                cpu_time_tier=cpu_time_tier, resume=resume,
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run_abba_comparison_inner(
    baseline_argv: list[str],
    candidate_argv: list[str],
    *,
    rounds: int,
    warmup: bool,
    cwd: str | Path | None,
    baseline_label: str,
    candidate_label: str,
    min_meaningful_speedup: float,
    timeout_s: float,
    fixed_work: bool,
    wait_quiet_s: float,
    control: bool,
    pin_cpu: str | None,
    env: dict[str, str] | None,
    clean_outputs: list[Path] | None,
    stdin_path: str | Path | None,
    batch: int,
    max_rounds: int | None,
    warnings: list[str],
    controls: list[ABBAResult],
    stdout_path: Path,
    expected_stdout_sha256: str | None = None,
    expected_output_files: dict[str | Path, str] | None = None,
    cpu_time_tier: bool = False,
    resume: ABBAResult | None = None,
) -> ABBAResult:
    def _is_candidate_label(label: str) -> bool:
        return label == candidate_label or label == f"{candidate_label}_warmup"

    def measure(argv: list[str], label: str) -> ExecSample:
        check_cand = _is_candidate_label(label)
        return exec_batch(
            argv, batch, label=label, cwd=cwd, timeout_s=timeout_s, pin_cpu=pin_cpu, env=env,
            clean_outputs=clean_outputs, stdin_path=stdin_path, stdout_path=stdout_path,
            expected_stdout_sha256=expected_stdout_sha256 if check_cand else None,
            expected_output_files=expected_output_files if check_cand else None,
        )

    def stdout_changed(label: str) -> bool:
        """Timed candidate output must equal the frozen output: a candidate must not act differently when timed."""
        if expected_stdout_sha256 is None or not _is_candidate_label(label):
            return False
        return _hash_regular_file(stdout_path) != expected_stdout_sha256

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
        gpu_c = host.get("unified_memory_gpu_contention") or {}
        if gpu_c.get("contended"):
            warnings.append(f"UNIFIED_MEMORY_GPU_CONTENTION({gpu_c.get('reason')})")
        else:
            warnings.append(f"HIGH_HOST_LOAD(loadavg_1m={host.get('loadavg_1m')})")

    cpu_controls: dict[str, dict[str, Any]] = {}

    schedule = sequential_look_schedule(rounds, max_rounds) if max_rounds is not None else []

    def run_control(phase: str, control_rounds: int, earlier: ABBAResult | None = None) -> bool:
        result = run_abba_comparison(
            baseline_argv, baseline_argv, rounds=control_rounds, warmup=warmup and earlier is None, cwd=cwd,
            baseline_label=f"{phase}_baseline_A", candidate_label=f"{phase}_baseline_B",
            fixed_work=True, timeout_s=timeout_s, pin_cpu=pin_cpu, env=env,
            clean_outputs=clean_outputs, stdin_path=stdin_path, batch=batch,
            wait_quiet_s=0.0 if earlier is not None else wait_quiet_s, resume=earlier,
        )
        if earlier is not None:
            controls[controls.index(earlier)] = result
        else:
            controls.append(result)
        # With complete hardware rounds, retain the candidate's interval even
        # when drift is too large for acceptance. Short screens use legacy limits.
        if control_rounds >= 5 and result.ok and result.pmu_ok:
            return True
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
            t_interval = evidence.get("speedup_95pct_t_interval")
            cpu_controls[phase] = {
                "passed": cpu_passed, "cpu_time_speedup": evidence.get("cpu_time_speedup"),
                "speedup_95pct_interval": interval,
                "resolution": max(interval["upper"] - 1.0, 1.0 - interval["lower"]) if interval else None,
                # Student-t versions, used by the CPU-time evidence tier.
                "t_interval": t_interval,
                "t_passed": None if not t_interval else t_interval["lower"] <= 1.0 <= t_interval["upper"],
                "t_resolution": (max(t_interval["upper"] - 1.0, 1.0 - t_interval["lower"])
                                 if t_interval else None),
                "pmu_seen": any(sample.pmu_ok for sample in result.samples),
                "host_steal_fraction": result.host_steal_fraction,
            }
            outcome = ("inconclusive: a paired interval needs at least 5 rounds" if cpu_passed is None
                       else "passed" if cpu_passed else "failed")
            prefix = f"AA_CONTROL_HARDWARE_UNAVAILABLE({phase})"
            warnings[:] = [w for w in warnings if not w.startswith(prefix)]  # a grown control replaces its verdict
            warnings.append(f"{prefix}: no hardware counters; the A/A control "
                            f"was judged on advisory CPU time only ({outcome}).")
            return True
        if not passed:
            warnings.append(f"AA_CONTROL_FAILED({phase}, verdict={result.verdict}, "
                            f"wall={result.wall_speedup}, cycles={result.cycle_reduction_ratio}, "
                            f"cv={result.noise_cv_pct:.2f}%)")
        return passed

    def before_veto(control_rounds: int) -> str | None:
        """More rounds can still narrow an incomplete control, so only a complete one decides."""
        if not cpu_time_tier or "before" not in cpu_controls or (schedule and control_rounds < schedule[-1]):
            return None
        return _cpu_control_veto("before", cpu_controls["before"])

    if control and not run_control("before", schedule[0] if schedule else rounds):
        if controls[0].verdict == "CHILD_CPU_UNACCOUNTED":
            return failed([], 0, "macOS counters exclude child work. Run the executable directly.",
                          "CHILD_CPU_UNACCOUNTED")
        reason = "baseline A/A control failed"
        if controls[0].ok and not any(s.pmu_ok or s.task_clock_ms for s in controls[0].samples):
            reason = "this host reports neither cycles nor CPU time (`cpu-xray doctor` says why)"
        return failed([], 0, f"Candidate was not measured: {reason}", "CONTROL_FAILED")
    veto = before_veto(schedule[0] if schedule else rounds) if control else None
    if veto:
        return failed([], 0, f"Candidate was not measured: {veto}, so the CPU-time gate cannot pass. "
                      "Use a quieter host, a longer workload or more --rounds.", "CONTROL_FAILED")

    if warmup and resume is None:
        warmups: list[ExecSample] = []
        for label, argv in ((baseline_label, baseline_argv), (candidate_label, candidate_argv)):
            sample = measure(argv, f"{label}_warmup")
            warmups.append(sample)
            if sample.output_mismatch:
                return failed(warmups, 0, f"{sample.label}: {sample.error}", "TIMED_OUTPUT_CHANGED")
            if sample.exit_code != 0:
                return failed(warmups, 0, f"{sample.label}: {sample.error or f'exited with code {sample.exit_code}'}")
            if stdout_changed(sample.label):
                return failed(warmups, 0, f"{sample.label}: stdout of a timed run differs from the frozen "
                              "baseline output", "TIMED_OUTPUT_CHANGED")

    samples: list[ExecSample] = list(resume.samples) if resume is not None else []
    base_samples = [s for s in samples if s.label == baseline_label]
    cand_samples = [s for s in samples if s.label == candidate_label]

    sequential: dict[str, Any] | None = None
    if schedule:
        sequential = {
            "enabled": True,
            "looks_planned": len(schedule),
            "schedule": schedule,
            "per_look_confidence": 1.0 - 0.05 / len(schedule),
            "method": "bonferroni_student_t_on_paired_round_logs",
            "looks": [],
            "decision": None,
        }
    total_rounds = schedule[-1] if schedule else rounds
    # Host steal counts only over the comparison's own rounds: time spent extending the control would dilute it.
    ticks = [0, 0] if resume is None else list(resume.host_steal_ticks or ()) or None
    tick_mark = read_proc_stat_steal()

    def steal_so_far() -> float | None:
        nonlocal ticks, tick_mark
        now = read_proc_stat_steal()
        ticks = [ticks[i] + now[i] - tick_mark[i] for i in (0, 1)] if ticks and tick_mark and now else None
        tick_mark = now
        return ticks[0] / ticks[1] if ticks and ticks[1] > 0 else None

    def stopped(reason: str) -> ABBAResult:
        """Give up part-way, keeping what the finished rounds showed."""
        result = failed(samples, r, f"Stopped early: {reason}", "CONTROL_FAILED")
        result.sequential = sequential
        result.host_steal_fraction, result.host_steal_ticks = steal_fraction, tuple(ticks) if ticks else None
        result.cpu_time_evidence = _cpu_time_evidence(base_samples, cand_samples, fixed_work=fixed_work,
                                                      min_meaningful_speedup=min_meaningful_speedup)
        if result.cpu_time_evidence.get("available"):
            result.cpu_time_evidence.update(aa_controls=cpu_controls, verdict="CPU_TIME_STOPPED_EARLY")
        return result

    steal_fraction: float | None = None
    r = resume.rounds if resume is not None else 0
    while r < total_rounds:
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
            s = measure(argv, lbl)
            samples.append(s)
            if s.output_mismatch:
                return failed(samples, r + 1, f"{lbl}: {s.error}", "TIMED_OUTPUT_CHANGED")
            if s.exit_code != 0:
                return failed(samples, r + 1, f"{lbl}: {s.error or f'exited with code {s.exit_code}'}")
            if stdout_changed(lbl):
                return failed(samples, r + 1, f"{lbl}: stdout of a timed run differs from the frozen baseline "
                              "output", "TIMED_OUTPUT_CHANGED")
            bucket.append(s)
        r += 1
        if sequential is not None and r in schedule:
            steal_fraction = steal_so_far()
            look = _sequential_decision(base_samples, cand_samples, samples,
                                        confidence=sequential["per_look_confidence"],
                                        threshold=min_meaningful_speedup,
                                        aa_resolution=(_aa_resolution(controls[0]) if controls and not cpu_controls
                                                       else (cpu_controls.get("before") or {}).get("t_resolution")),
                                        steal=steal_fraction, control_can_grow=control and r < schedule[-1],
                                        control_steal=(cpu_controls.get("before") or {}).get("host_steal_fraction"))
            look["rounds"] = r
            sequential["looks"].append(look)
            if look["decision"] != "continue" or r == schedule[-1]:
                sequential["decision"] = "gain" if look["decision"] == "gain" else (
                    "no_gain" if look["decision"] == "no_gain" else "undecided")
                break
            if control:
                target = schedule[schedule.index(r) + 1]
                if not run_control("before", target, controls[0]):
                    return stopped("extending the baseline A/A control failed")
                veto = before_veto(target)
                if veto:
                    return stopped(f"{veto} after {target} rounds, so the CPU-time gate cannot pass. "
                                   "Use a quieter host or a longer workload.")
                tick_mark = read_proc_stat_steal()
    rounds = r
    if sequential is None:
        steal_fraction = steal_so_far()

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
    quiet = (host.get("quiet_for_timing") is True and end_host.get("quiet_for_timing") is True
             and (resume is None or resume.quiet_for_timing))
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
    elif any(sample.child_cpu_ms > 0 for sample in samples):
        pmu_ok = False
        verdict = "CHILD_CPU_UNACCOUNTED"
        warnings.append("macOS process counters exclude child CPU work. Benchmark the executable directly.")
    elif not pmu_ok or not residency_known:
        verdict = "HARDWARE_EVIDENCE_UNAVAILABLE"
    elif not quiet or min_pcore < 0.90 or (cv_pct > 8.0 and not (control and rounds >= 5)):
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
        host_steal_fraction=steal_fraction,
        host_steal_ticks=tuple(ticks) if ticks else None,
        batch=batch,
        stdin_path=str(Path(stdin_path).absolute()) if stdin_path is not None else None,
        sequential=sequential,
    )
    if steal_fraction is not None and steal_fraction > 0.02:
        result.warnings.append(f"HYPERVISOR_STEAL(steal={100 * steal_fraction:.2f}% of CPU time during timing)")
    if control and not run_control("after", rounds):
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
    if control and rounds >= 5 and result.ok and result.pmu_ok:
        gate = _hardware_gate(result, base_samples, cand_samples, min_meaningful_speedup)
        result.hardware_gate = gate
        if not gate["controls_valid"]:
            result.ok = False
            result.verdict = "CONTROL_FAILED"
            result.warnings.append("A/A controls lack valid quiet hardware evidence or paired drift exceeds 25%.")
        elif result.verdict == "VERIFIED_FASTER" and not gate["passed"]:
            result.verdict = "UNCERTAINTY"
            result.warnings.append("Paired Student-t lower bounds did not clear the required gain.")
    return result
