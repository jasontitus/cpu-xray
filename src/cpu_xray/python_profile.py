"""Portable, explicitly instrumented Python main-thread CPU attribution."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
from typing import Any

from .hotspot import HotspotEntry, HotspotReport
from .sinks import stdout_sink


@dataclass
class PythonProfileEntry(HotspotEntry):
    primitive_calls: int = 0
    total_calls: int = 0
    callers: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PythonProfileReport(HotspotReport):
    profiling_provenance: dict[str, Any] = field(default_factory=dict)


_SIMPLE_FLAGS = {"-B", "-E", "-I", "-O", "-OO", "-q", "-s", "-S", "-u",
                 "-v", "-vv", "-b", "-bb", "-P", "-d"}
_X_OPTIONS = {"utf8", "dev", "warn_default_encoding", "pycache_prefix",
              "int_max_str_digits", "no_debug_ranges", "faulthandler"}
_LIMITATIONS = [
    "PYTHON_PROFILE_INSTRUMENTED: stdlib function profiling with time.thread_time; instrumentation overhead changes execution costs, not an uninstrumented benchmark. See profiling_provenance.backend.",
    "MAIN_THREAD_ONLY: CPU time excludes other threads and child processes; blocking wall time is not CPU work.",
    "C_CALLS_AGGREGATED: C/extension calls are opaque function entries, not native instructions or PMU events.",
    "FUNCTION_IDENTITY_SCOPE: code objects sharing filename, line and name are aggregated; inclusive times and caller edges may overlap and never form the denominator.",
    "STARTUP_SCOPE: target imports, compilation and startup are included; interpreter startup is excluded. Runner/profiler overhead is present, and the runner preloads stdlib modules.",
    "SHUTDOWN_SCOPE: atexit callbacks and interpreter-shutdown finalizers still run normally but are not profiled; this is not complete process CPU time.",
    "AMDAHL_UNAVAILABLE: diagnostic instrumented shares are not speedup predictions; no sampling or separate PMU execution is performed.",
]


def _command(argv: list[str]) -> tuple[list[str], dict[str, Any]]:
    if not isinstance(argv, (list, tuple)) or not argv or any(
        not isinstance(arg, str) or "\0" in arg for arg in argv
    ) or not argv[0]:
        raise ValueError("Expected a Python interpreter followed by a script, -m module, or -c code")
    flags = []
    index = 1
    options_ended = False
    while index < len(argv):
        arg = argv[index]
        if arg == "--":
            options_ended = True
            index += 1
            break
        if arg in ("-m", "-c") or not arg.startswith("-"):
            break
        if arg in _SIMPLE_FLAGS:
            flags.append(arg)
            index += 1
            continue
        if arg in ("-W", "-X", "--check-hash-based-pycs"):
            if index + 1 >= len(argv):
                raise ValueError("Missing value for Python option " + arg)
            value = argv[index + 1]
            consumed = 2
        elif arg.startswith(("-W", "-X")):
            value, arg, consumed = arg[2:], arg[:2], 1
        else:
            raise ValueError("Unsupported Python interpreter option: " + arg)
        if arg == "-X" and value.split("=", 1)[0] not in _X_OPTIONS:
            raise ValueError("Unsupported Python -X option: " + value)
        if arg == "--check-hash-based-pycs" and value not in ("default", "always", "never"):
            raise ValueError("Invalid --check-hash-based-pycs value")
        flags.extend(argv[index:index + consumed])
        index += consumed
    if index >= len(argv) or argv[index] == "-":
        raise ValueError("Interactive Python and stdin scripts cannot be profiled; supply a script, -m, or -c")
    mode = "script"
    if not options_ended and argv[index] in ("-m", "-c"):
        mode = "module" if argv[index] == "-m" else "code"
        index += 1
        if index >= len(argv):
            raise ValueError("Missing Python module or code")
    target = argv[index]
    if mode == "module" and (not target or target.startswith("-")):
        raise ValueError("Invalid Python module name")
    if mode == "script" and target.endswith((".pyc", ".pyo", ".zip", ".pyz")):
        raise ValueError("Only Python source scripts, -m modules, and -c code are supported")
    return flags, {"mode": mode, "target": target, "args": list(argv[index + 1:]), "argv": list(argv)}

def _number(value: Any, name: str, *, integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Invalid Python profile " + name)
    if integer and not isinstance(value, int):
        raise ValueError("Invalid Python profile " + name)
    try:
        valid = math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Invalid Python profile " + name)
    return value


def _validated_row(row: Any, *, caller: bool = False, counts_only: bool = False) -> tuple[str, int, str]:
    fields = {"file", "line", "name", "primitive_calls", "total_calls", "exclusive_s", "inclusive_s"}
    if not caller:
        fields.add("callers")
    if not isinstance(row, dict) or set(row) != fields:
        raise ValueError("Malformed Python profile function/caller")
    filename, name = row["file"], row["name"]
    if not isinstance(filename, str) or not filename or not isinstance(name, str) or not name:
        raise ValueError("Invalid Python profile function identity")
    _number(row["line"], "line", integer=True)
    _number(row["total_calls"], "total_calls", integer=True)
    if caller and counts_only:
        if any(row[key] is not None for key in ("primitive_calls", "exclusive_s", "inclusive_s")):
            raise ValueError("Unavailable profile caller measurements must be null")
        return filename, row["line"], name
    _number(row["primitive_calls"], "primitive_calls", integer=True)
    for key in ("exclusive_s", "inclusive_s"):
        _number(row[key], key)
        if not math.isfinite(row[key] * 1000.0):
            raise ValueError("Python profile time overflows milliseconds")
    if (row["primitive_calls"] > row["total_calls"]
            or (row["exclusive_s"] > row["inclusive_s"]
                and not math.isclose(row["exclusive_s"], row["inclusive_s"], rel_tol=1e-9, abs_tol=0))):
        raise ValueError("Inconsistent Python profile call counts or times")
    return filename, row["line"], name


def _identity(row: dict[str, Any]) -> str:
    return "{}:{}:{}".format(row["file"], row["line"], row["name"])


def _provenance(value: Any) -> dict[str, Any]:
    fields = {"interpreter", "python_version", "implementation", "backend", "requested_argv", "requested_cwd", "cwd"}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("Malformed Python profiling provenance")
    for name in fields - {"requested_argv"}:
        if not isinstance(value[name], str) or not value[name] or "\0" in value[name]:
            raise ValueError("Invalid Python profiling provenance " + name)
    for name in ("interpreter", "requested_cwd", "cwd"):
        if not os.path.isabs(value[name]):
            raise ValueError("Python profiling provenance paths must be absolute")
    if (not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value["python_version"])
            or tuple(map(int, value["python_version"].split("."))) < (3, 9, 0)
            or not value["implementation"].isidentifier()):
        raise ValueError("Invalid Python profiling interpreter version/implementation")
    if value["backend"] not in ("cProfile", "profile"):
        raise ValueError("Unknown Python profiling backend")
    if value["backend"] == "cProfile" and (
            value["implementation"] != "cpython" or tuple(map(int, value["python_version"].split("."))) >= (3, 12)):
        raise ValueError("cProfile cannot establish main-thread CPU scope on this interpreter")
    argv = value["requested_argv"]
    if (not isinstance(argv, list) or not argv or not argv[0]
            or any(not isinstance(arg, str) or "\0" in arg for arg in argv)):
        raise ValueError("Invalid Python profiling requested argv")
    return value


def _report(payload: Any, binary: str, top_k: int) -> PythonProfileReport:
    if (not isinstance(payload, dict) or set(payload) != {"version", "timer", "rows", "provenance"}
            or type(payload["version"]) is not int or payload["version"] != 1
            or payload["timer"] != "time.thread_time" or not isinstance(payload["rows"], list)):
        raise ValueError("Malformed Python profile payload")
    provenance = _provenance(payload["provenance"])
    if provenance["requested_argv"][0] != binary:
        raise ValueError("Python profiling interpreter does not match requested command")
    counts_only = provenance["backend"] == "profile"
    rows = payload["rows"]
    seen = set()
    for row in rows:
        key = _validated_row(row)
        if key in seen:
            raise ValueError("Duplicate Python profile function identity")
        seen.add(key)
        if not isinstance(row["callers"], list):
            raise ValueError("Malformed Python profile callers")
        callers = set()
        for caller in row["callers"]:
            key = _validated_row(caller, caller=True, counts_only=counts_only)
            if key in callers:
                raise ValueError("Duplicate Python profile caller identity")
            callers.add(key)
    try:
        total_s = math.fsum(row["exclusive_s"] for row in rows)
        total = total_s * 1000.0
    except OverflowError as exc:
        raise ValueError("Python profile total overflows") from exc
    if not math.isfinite(total):
        raise ValueError("Python profile total overflows")
    # Distinct code objects sharing a source identity can nest; their merged
    # cumulative time is bounded by primitive calls, not one denominator.
    for row in rows:
        for measurement in chain((row,), row["callers"]):
            inclusive = measurement["inclusive_s"]
            if inclusive is None:
                continue
            ratio = inclusive / total_s if total_s else (0.0 if inclusive == 0 else math.inf)
            bound = max(1, measurement["primitive_calls"])
            if not math.isfinite(ratio) or (ratio > bound and not math.isclose(ratio, bound, rel_tol=1e-9, abs_tol=0)):
                raise ValueError("Python profile inclusive time exceeds its call-count CPU bound")
    report = PythonProfileReport(mode="python_profile", total_weight=total,
                                 weight_unit="instrumented main-thread CPU ms", warnings=list(_LIMITATIONS),
                                 profiling_provenance=provenance)
    if counts_only:
        report.warnings.append("CALLER_TIMING_UNAVAILABLE: stdlib profile supplies caller total counts only; caller primitive counts and CPU times are null. Top caller is selected by call count.")
    if any(not os.path.isabs(row["file"]) and row["file"] != "~" and not row["file"].startswith("<") for row in rows):
        report.warnings.append("RELATIVE_SOURCE_UNRESOLVED: relative code filenames retain their recorded identity; no absolute source location is inferred from the launch cwd.")
    ordered = sorted(rows, key=lambda row: (-row["exclusive_s"], _identity(row)))
    for rank, row in enumerate(ordered[:top_k], 1):
        callers = []
        for caller in sorted(row["callers"], key=lambda c: (-(c["total_calls"] if counts_only else c["inclusive_s"]), _identity(c))):
            callers.append({"function": _identity(caller), "file": caller["file"], "line": caller["line"],
                            "name": caller["name"], "primitive_calls": caller["primitive_calls"],
                            "total_calls": caller["total_calls"],
                            "exclusive_cpu_ms": caller["exclusive_s"] * 1000.0 if caller["exclusive_s"] is not None else None,
                            "inclusive_cpu_ms": caller["inclusive_s"] * 1000.0 if caller["inclusive_s"] is not None else None})
        exclusive, inclusive = row["exclusive_s"] * 1000.0, row["inclusive_s"] * 1000.0
        exclusive_pct = row["exclusive_s"] / total_s * 100 if total_s else 0.0
        inclusive_pct = row["inclusive_s"] / total_s * 100 if total_s else 0.0
        if not math.isfinite(exclusive_pct) or not math.isfinite(inclusive_pct):
            raise ValueError("Python profile percentages must be finite")
        identity = _identity(row)
        report.hotspots.append(PythonProfileEntry(
            rank=rank, symbol=identity, demangled=identity, bare_name=row["name"], binary=provenance["interpreter"],
            exclusive_pct=exclusive_pct, inclusive_pct=inclusive_pct,
            exclusive_weight=exclusive, inclusive_weight=inclusive,
            top_caller=callers[0]["function"] if callers else "",
            source_location="{}:{}".format(row["file"], row["line"]) if os.path.isabs(row["file"]) else None,
            amdahl_speedup_if_1_5x=None, amdahl_speedup_if_2_0x=None, amdahl_max_ceiling=None,
            primitive_calls=row["primitive_calls"], total_calls=row["total_calls"], callers=callers))
    return report


def discover_python_profile(
    argv: list[str], cwd: str | Path | None = None, top_k: int = 10, timeout_s: float = 30,
) -> HotspotReport:
    """Execute fixed work once under a stdlib profiler in the requested interpreter/venv.

    Supported interpreter flags are preserved; interactive, stdin, bytecode/zip
    scripts and unknown flags are rejected instead of silently retargeted.
    Failures never produce a successful partial report.
    """
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")
    flags, config = _command(argv)
    directory = Path(cwd).resolve() if cwd is not None else Path.cwd()
    config["cwd"] = str(directory)
    if config["mode"] == "script" and (directory / config["target"]).is_dir():
        raise ValueError("Directory entry points are unsupported; use -m")
    runner = Path(__file__).with_name("python_runner.py")
    with tempfile.TemporaryDirectory(prefix="cpu-xray-python-") as temporary:
        output = Path(temporary) / "profile.json"
        command = [argv[0], *flags, str(runner.resolve()), str(output), json.dumps(config)]
        with tempfile.TemporaryFile() as stderr:
            try:
                with stdout_sink() as sink:
                    process = subprocess.Popen(command, cwd=directory, stdout=sink, stderr=stderr,
                                               start_new_session=os.name == "posix")
                try:
                    process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired as exc:
                    if os.name == "posix":
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        process.kill()
                    process.wait()
                    raise RuntimeError("Python profiling target timed out after {} seconds".format(timeout_s)) from exc
            except OSError as exc:
                raise RuntimeError("Cannot execute Python profiling target: " + str(exc)) from exc
            if process.returncode:
                stderr.seek(max(0, stderr.seek(0, os.SEEK_END) - 8192))
                detail = stderr.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError("Python profiling target exited with code {}: {}".format(process.returncode, detail))
        try:
            with output.open(encoding="utf-8") as source:
                payload = json.load(source)
            report = _report(payload, argv[0], top_k)
            provenance = report.profiling_provenance
            if provenance["requested_argv"] != list(argv) or provenance["requested_cwd"] != str(directory):
                raise ValueError("Python profiling provenance does not match requested execution")
            return report
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            raise RuntimeError("Invalid Python profiling output (requires a Python >= 3.9 interpreter): " + str(exc)) from exc
