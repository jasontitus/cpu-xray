"""`cpu-xray doctor`: what this host can measure, and what each command can conclude here.

The report runs one trivial command under the native runner to learn whether
hardware counters and task-clock CPU time are actually exposed (a CPU model or a
`perf` binary does not prove that), then checks for the external tools and ISA
features each backend needs. It changes nothing on the host.
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any

from .install_hints import install_command


def _which(name: str) -> str | None:
    return shutil.which(name)


def _first(*names: str) -> str | None:
    for name in names:
        found = _which(name)
        if found:
            return found
    return None


def _read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def _sysctl_bool(key: str) -> bool:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        return out == "1"
    except (OSError, subprocess.SubprocessError):
        return False


def detect_apple_silicon_features() -> dict[str, Any]:
    """Query Apple Silicon ARMv8/v9 SIMD & matrix feature flags (`NEON`, `BF16`, `I8MM`, `SME`, `SME2`)."""
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return {"available": False}
    flags = {
        "neon": _sysctl_bool("hw.optional.AdvSIMD") or _sysctl_bool("hw.optional.neon"),
        "dotprod": _sysctl_bool("hw.optional.arm.FEAT_DotProd"),
        "fp16": _sysctl_bool("hw.optional.arm.FEAT_FP16") or _sysctl_bool("hw.optional.neon_fp16"),
        "bf16": _sysctl_bool("hw.optional.arm.FEAT_BF16"),
        "i8mm": _sysctl_bool("hw.optional.arm.FEAT_I8MM"),
        "sme": _sysctl_bool("hw.optional.arm.FEAT_SME"),
        "sme2": _sysctl_bool("hw.optional.arm.FEAT_SME2"),
    }
    xctrace_path: str | None = None
    if _which("xcrun"):
        try:
            xp = subprocess.run(["xcrun", "--find", "xctrace"], capture_output=True, text=True, timeout=3)
            if xp.returncode == 0 and xp.stdout.strip():
                xctrace_path = xp.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "available": True,
        "features": flags,
        "active_simd_extensions": [k.upper() for k, v in flags.items() if v],
        "has_sme2": flags["sme2"],
        "xctrace": xctrace_path,
    }


def _probe_runner() -> dict[str, Any]:
    from .profiler import exec_with_counters

    try:
        sample = exec_with_counters(["true"], label="doctor_probe", timeout_s=30.0)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"ok": False, "error": f"native runner unavailable: {error}"}
    return {
        "ok": sample.exit_code == 0,
        "error": sample.error,
        "hardware_counters": sample.pmu_ok,
        "core_residency_known": sample.residency_known,
        "task_clock": sample.task_clock_ms is not None,
        "counter_source": sample.counter_source,
    }


def _probe_perf_recording() -> bool:
    """Check recording permissions with the same event and call graph as discovery."""
    from .linux_perf import is_perf_data, record_command

    try:
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "probe.data"
            _, warnings = record_command(["true"], data)
            failed = any(w.startswith(("PERF_RECORD_EXIT", "PERF_RECORD_KILLED", "CAPTURE_TIME_LIMIT"))
                         for w in warnings)
            return not failed and is_perf_data(data)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return False


def _valgrind_tools(valgrind: str | None) -> dict[str, bool]:
    if not valgrind:
        return {"cachegrind": False, "dhat": False}
    tools = {}
    for tool in ("cachegrind", "dhat"):
        try:
            proc = subprocess.run([valgrind, f"--tool={tool}", "--help"], capture_output=True, text=True, timeout=20)
            tools[tool] = proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            tools[tool] = False
    return tools


def diagnose() -> dict[str, Any]:
    from .ir_asm_analyzer import _find_llvm_tool
    from .profiler import inspect_apple_unified_contention

    system = platform.system()
    machine = platform.machine()
    is_darwin_arm64 = system == "Darwin" and machine.lower() in ("arm64", "aarch64")

    tools: dict[str, Any] = {
        "c_compiler": _first("clang", "cc", "gcc"),
        "clang": _find_llvm_tool("clang"),
        "llvm_mca": _find_llvm_tool("llvm-mca"),
        "llvm_symbolizer": _find_llvm_tool("llvm-symbolizer"),
        "llvm_objdump": _find_llvm_tool("llvm-objdump"),
        "rust_demangler": _first("rustfilt", "llvm-cxxfilt"),
        "valgrind": _which("valgrind"),
    }
    search_tools = ("clang", "llvm-size", "llvm-nm")
    search_missing = [tool for tool in search_tools if not _which(tool)]
    perf_info: dict[str, Any] = {}
    apple_info: dict[str, Any] = {"available": False}
    unified_contention: dict[str, Any] = {"applicable": False, "contended": False}
    if system == "Linux":
        from .linux_perf import find_perf

        perf_info = {"perf": find_perf(), "perf_event_paranoid": _read_int("/proc/sys/kernel/perf_event_paranoid")}
        if perf_info["perf"]:
            perf_info["perf_record"] = _probe_perf_recording()
    elif system == "Darwin":
        tools["sample"] = "/usr/bin/sample" if Path("/usr/bin/sample").exists() else None
        tools["xcrun"] = _which("xcrun")
        tools["footprint"] = "/usr/bin/footprint" if Path("/usr/bin/footprint").exists() else _which("footprint")
        apple_info = detect_apple_silicon_features()
        if apple_info.get("xctrace"):
            tools["xctrace"] = apple_info["xctrace"]
        unified_contention = inspect_apple_unified_contention()
    tools.update(perf_info)
    vg = _valgrind_tools(tools["valgrind"])
    runner = _probe_runner() if tools["c_compiler"] else {"ok": False, "error": "no C compiler for the native runner"}

    hardware = runner.get("ok") and runner.get("hardware_counters") and runner.get("core_residency_known")
    cpu_time = runner.get("ok") and runner.get("task_clock")
    if system == "Linux":
        sampler = "perf" if perf_info.get("perf_record") else None
    elif system == "Darwin":
        if apple_info.get("xctrace") and tools.get("sample"):
            sampler = "sample + xctrace (Time Profiler / DWARF instructions)"
        elif tools.get("sample"):
            sampler = "sample"
        else:
            sampler = None
    else:
        sampler = None

    capabilities = {
        "hotspot_discovery": (
            f"time sampling with {sampler}" if sampler
            else "instruction counts (Cachegrind fallback)" if vg["cachegrind"]
            else "unavailable (perf recording failed)" if perf_info.get("perf")
            else "unavailable: install perf (Linux) or Xcode Command Line Tools (macOS)"
        ),
        "acceptance_evidence": (
            "hardware: cycles, instructions and core residency" if hardware
            else "cpu-time: task-clock CPU time judged against A/A controls (weaker than hardware)" if cpu_time
            else "wall time only: iterate/confirm cannot accept candidates"
        ),
        "instruction_count_diagnostics": (
            "Cachegrind" if vg["cachegrind"]
            else "native PMU instructions (proc_pid_rusage) + llvm-mca" if (is_darwin_arm64 and hardware)
            else "unavailable (install valgrind)"
        ),
        "allocation_profiling": (
            "DHAT" if vg["dhat"]
            else "native peak physical footprint + page faults (rusage/footprint)" if is_darwin_arm64
            else "unavailable (install valgrind)"
        ),
        "loop_simulation": "llvm-mca" if tools["llvm_mca"] else "unavailable (install llvm)",
    }
    if system in ("Darwin", "Linux") and machine.lower() in ("arm64", "aarch64", "x86_64", "amd64"):
        capabilities["kernel_search"] = (
            "missing " + ", ".join(search_missing) if search_missing else
            "local CPU and wall clocks with optional counters (requires Clang sanitizers)"
        )
        guests = [isa for isa in ("x86_64", "aarch64") if _which("qemu-" + isa)]
        if not search_missing and guests and _which("ld.lld"):
            capabilities["kernel_emulation"] = "guest instruction counts for " + ", ".join(guests)
    if apple_info.get("available"):
        exts = ", ".join(apple_info.get("active_simd_extensions") or []) or "NEON"
        capabilities["apple_silicon_isa"] = f"{exts} (has_sme2={apple_info['has_sme2']})"

    advice: list[str] = []
    if system == "Linux" and not perf_info.get("perf"):
        advice.append(f"Install perf ({install_command('perf')}) for time-sampled hotspots, "
                      "or set CPU_XRAY_PERF to a working binary.")
    elif perf_info.get("perf_record") is False:
        advice.append("The perf recording probe failed. Check event permissions and VM support for sampling.")
    paranoid = perf_info.get("perf_event_paranoid")
    if system == "Linux" and isinstance(paranoid, int) and paranoid > 2:
        advice.append(f"perf_event_paranoid={paranoid} blocks unprivileged counters; 2 or lower is needed "
                      "(sysctl kernel.perf_event_paranoid=2).")
    if runner.get("ok") and not runner.get("hardware_counters"):
        advice.append("No hardware PMU is exposed (common in VMs). "
                      + ("Acceptance falls back to CPU time with A/A controls; use bare metal for hardware-grade evidence."
                         if runner.get("task_clock") else "Without CPU time either, `iterate` cannot accept a change here."))
    if not vg["cachegrind"] and not is_darwin_arm64:
        advice.append("Install valgrind for deterministic instruction counts (simulate) and DHAT allocation "
                      "profiles (memory).")
    if is_darwin_arm64 and not apple_info.get("xctrace"):
        advice.append("Install Xcode (`xcrun xctrace`) if you need sampled release-instruction PC profiles (`discover --instructions`).")
    if unified_contention.get("contended"):
        advice.append(f"Unified-memory GPU contention active ({unified_contention.get('reason')}): wait for GPU idle before timing CPU benchmarks.")
    if not tools["llvm_mca"]:
        advice.append("Install LLVM (`brew install llvm` on macOS: llvm-mca, llvm-symbolizer, llvm-objdump) for loop simulation and "
                      "exact-instruction attribution.")
    report: dict[str, Any] = {
        "platform": {"system": system, "machine": machine, "cpus": os.cpu_count()},
        "tools": tools,
        "valgrind_tools": vg,
        "runner_probe": runner,
        "capabilities": capabilities,
        "advice": advice,
    }
    if apple_info.get("available"):
        report["apple_silicon"] = apple_info
    if unified_contention.get("applicable"):
        report["unified_memory_gpu_contention"] = unified_contention
    return report


def render(report: dict[str, Any]) -> str:
    plat = report["platform"]
    lines = [f"cpu-xray doctor: {plat['system']} {plat['machine']}, {plat['cpus']} CPUs", "", "Capabilities:"]
    for key, value in report["capabilities"].items():
        lines.append(f"  {key.replace('_', ' ')}: {value}")
    lines.extend(["", "Tools:"])
    for key, value in report["tools"].items():
        lines.append(f"  {key}: {value if value is not None else 'missing'}")
    probe = report["runner_probe"]
    lines.append(f"  runner probe: ok={probe.get('ok')} hardware_counters={probe.get('hardware_counters')} "
                 f"task_clock={probe.get('task_clock')} source={probe.get('counter_source')}")
    um = report.get("unified_memory_gpu_contention")
    if isinstance(um, dict) and um.get("applicable"):
        st = f"CONTENDED ({um.get('reason')})" if um.get("contended") else "quiet"
        lines.append(f"  unified memory / GPU lock: {st}")
    if report["advice"]:
        lines.extend(["", "Advice:"])
        lines.extend(f"  - {item}" for item in report["advice"])
    return "\n".join(lines) + "\n"
