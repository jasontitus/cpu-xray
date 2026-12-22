"""`cpu-xray doctor`: what this host can measure, and what each command can conclude here.

The report runs one trivial command under the native runner to learn whether
hardware counters and task-clock CPU time are actually exposed (a CPU model or a
`perf` binary does not prove that), then checks for the external tools each
backend needs. It changes nothing on the host.
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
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

    system = platform.system()
    tools: dict[str, Any] = {
        "c_compiler": _first("clang", "cc", "gcc"),
        "clang": _find_llvm_tool("clang"),
        "llvm_mca": _find_llvm_tool("llvm-mca"),
        "llvm_symbolizer": _find_llvm_tool("llvm-symbolizer"),
        "llvm_objdump": _find_llvm_tool("llvm-objdump"),
        "rust_demangler": _first("rustfilt", "llvm-cxxfilt"),
        "valgrind": _which("valgrind"),
    }
    perf_info: dict[str, Any] = {}
    if system == "Linux":
        from .linux_perf import find_perf

        perf_info = {"perf": find_perf(), "perf_event_paranoid": _read_int("/proc/sys/kernel/perf_event_paranoid")}
    elif system == "Darwin":
        tools["sample"] = "/usr/bin/sample" if Path("/usr/bin/sample").exists() else None
        tools["xcrun"] = _which("xcrun")
    tools.update(perf_info)
    vg = _valgrind_tools(tools["valgrind"])
    runner = _probe_runner() if tools["c_compiler"] else {"ok": False, "error": "no C compiler for the native runner"}

    hardware = runner.get("ok") and runner.get("hardware_counters") and runner.get("core_residency_known")
    cpu_time = runner.get("ok") and runner.get("task_clock")
    if system == "Linux":
        sampler = "perf" if perf_info.get("perf") else None
    elif system == "Darwin":
        sampler = "sample" if tools.get("sample") else None
    else:
        sampler = None

    capabilities = {
        "hotspot_discovery": (
            f"time sampling with {sampler}" if sampler
            else "instruction counts (Cachegrind fallback)" if vg["cachegrind"]
            else "unavailable: install perf (Linux) or Valgrind"
        ),
        "acceptance_evidence": (
            "hardware: cycles, instructions and core residency" if hardware
            else "cpu-time: task-clock CPU time judged against A/A controls (weaker than hardware)" if cpu_time
            else "wall time only: iterate/confirm cannot accept candidates"
        ),
        "instruction_count_diagnostics": "Cachegrind" if vg["cachegrind"] else "unavailable (install valgrind)",
        "allocation_profiling": "DHAT" if vg["dhat"] else "unavailable (install valgrind)",
        "loop_simulation": "llvm-mca" if tools["llvm_mca"] else "unavailable (install llvm)",
    }
    advice: list[str] = []
    if system == "Linux" and not perf_info.get("perf"):
        advice.append(f"Install perf ({install_command('perf')}) for time-sampled hotspots, "
                      "or set CPU_XRAY_PERF to a working binary.")
    paranoid = perf_info.get("perf_event_paranoid")
    if system == "Linux" and isinstance(paranoid, int) and paranoid > 2:
        advice.append(f"perf_event_paranoid={paranoid} blocks unprivileged counters; 2 or lower is needed "
                      "(sysctl kernel.perf_event_paranoid=2).")
    if runner.get("ok") and not runner.get("hardware_counters"):
        advice.append("No hardware PMU is exposed (common in VMs). Acceptance falls back to CPU time with A/A "
                      "controls; use bare metal for hardware-grade evidence.")
    if not vg["cachegrind"]:
        advice.append("Install valgrind for deterministic instruction counts (simulate) and DHAT allocation "
                      "profiles (memory).")
    if not tools["llvm_mca"]:
        advice.append("Install LLVM (llvm-mca, llvm-symbolizer, llvm-objdump) for loop simulation and "
                      "exact-instruction attribution.")
    return {
        "platform": {"system": system, "machine": platform.machine(), "cpus": os.cpu_count()},
        "tools": tools,
        "valgrind_tools": vg,
        "runner_probe": runner,
        "capabilities": capabilities,
        "advice": advice,
    }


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
    if report["advice"]:
        lines.extend(["", "Advice:"])
        lines.extend(f"  - {item}" for item in report["advice"])
    return "\n".join(lines) + "\n"
