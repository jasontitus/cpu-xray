"""Startup analysis for short-running CLI tools.

Short commands often spend most of their wall time before `main` does any
work: importing Python modules or loading and relocating shared libraries.
`analyze_startup` measures the command's wall time with a clean environment,
then reruns it with `PYTHONPROFILEIMPORTTIME=1` (every Python process reports
per-module import times) and `LD_DEBUG=statistics` (glibc's dynamic loader
reports its own startup cost), and summarizes both.

Instrumented runs are slower than clean ones; their numbers explain where
startup goes, and the clean runs give the wall time to compare against.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from typing import Any

_IMPORT_LINE = re.compile(r"^import time:\s+(\d+)\s+\|\s+(\d+)\s+\|(\s+)(\S+)\s*$")
_LOADER_TOTAL = re.compile(r"total startup time in dynamic loader:\s+(\d+)")
_LOADER_RELOC = re.compile(r"time needed for relocation:\s+(\d+)")
_LOADER_LOAD = re.compile(r"time needed to load objects:\s+(\d+)")
_LOADER_RELOCS = re.compile(r"^\s*(?:\d+:\s*)?number of relocations:\s+(\d+)")


def parse_importtime(stderr: str) -> list[dict[str, Any]]:
    """Rows of (module, self_us, cumulative_us, depth) from `-X importtime` output.

    Depth 0 is an import made directly by the program or by interpreter startup.
    Lines from several Python processes are all returned.
    """
    rows = []
    for line in stderr.splitlines():
        match = _IMPORT_LINE.match(line)
        if not match:
            continue
        self_us, cumulative_us, indent, module = match.groups()
        rows.append({"module": module, "self_us": int(self_us), "cumulative_us": int(cumulative_us),
                     "depth": max(0, (len(indent) - 1) // 2)})
    return rows


def parse_loader_statistics(stderr: str) -> list[dict[str, int]]:
    """One record per process from glibc `LD_DEBUG=statistics` output (TSC cycles)."""
    records: list[dict[str, int]] = []
    for line in stderr.splitlines():
        if (match := _LOADER_TOTAL.search(line)):
            records.append({"total_cycles": int(match.group(1))})
        elif records and (match := _LOADER_RELOC.search(line)):
            records[-1]["relocation_cycles"] = int(match.group(1))
        elif records and (match := _LOADER_LOAD.search(line)):
            records[-1]["load_cycles"] = int(match.group(1))
        elif records and (match := _LOADER_RELOCS.search(line)) and "relocations" not in records[-1]:
            records[-1]["relocations"] = int(match.group(1))
    return records


def python_interpreter(argv: list[str], cwd: str | Path | None = None) -> str | None:
    """The Python interpreter the command starts, if it visibly starts one."""
    if not argv:
        return None
    first = argv[0]
    if re.match(r"^python[0-9.]*$", os.path.basename(first)):
        return shutil.which(first) or first
    path = Path(first) if os.sep in first else Path(shutil.which(first) or first)
    if not path.is_absolute() and cwd is not None:
        path = Path(cwd) / path
    try:
        with path.open("rb") as handle:
            head = handle.readline(256).decode(errors="replace").strip()
    except OSError:
        return None
    if not head.startswith("#!") or "python" not in head:
        return None
    parts = head[2:].split()
    if parts and os.path.basename(parts[0]) == "env":
        parts = [p for p in parts[1:] if not p.startswith("-")]
        return shutil.which(parts[0]) if parts else None
    return parts[0] if parts else None


def _run(argv: list[str], *, cwd, env, timeout_s: float, stdin_path) -> tuple[float, int, str]:
    stdin = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
    try:
        start = time.perf_counter()
        proc = subprocess.run(argv, cwd=cwd, env=env, stdin=stdin, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, timeout=timeout_s)
        elapsed = (time.perf_counter() - start) * 1000.0
    finally:
        if stdin is not subprocess.DEVNULL:
            stdin.close()
    return elapsed, proc.returncode, proc.stderr.decode(errors="replace")


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


def analyze_startup(argv: list[str], *, cwd: str | Path | None = None, repeat: int = 5, top: int = 15,
                    timeout_s: float = 120.0, stdin_path: str | Path | None = None) -> dict[str, Any]:
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    base_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPROFILEIMPORTTIME", "LD_DEBUG")}
    probe_env = dict(base_env, PYTHONPROFILEIMPORTTIME="1", LD_DEBUG="statistics")
    clean, instrumented, exit_codes = [], [], set()
    import_runs: list[list[dict[str, Any]]] = []
    loader_runs: list[list[dict[str, int]]] = []
    _run(argv, cwd=cwd, env=base_env, timeout_s=timeout_s, stdin_path=stdin_path)  # warm the page cache
    for _ in range(repeat):
        wall, code, _ = _run(argv, cwd=cwd, env=base_env, timeout_s=timeout_s, stdin_path=stdin_path)
        clean.append(wall)
        exit_codes.add(code)
        wall, code, stderr = _run(argv, cwd=cwd, env=probe_env, timeout_s=timeout_s, stdin_path=stdin_path)
        instrumented.append(wall)
        exit_codes.add(code)
        import_runs.append(parse_importtime(stderr))
        loader_runs.append(parse_loader_statistics(stderr))

    report: dict[str, Any] = {
        "command": list(argv),
        "repeat": repeat,
        "exit_codes": sorted(exit_codes),
        "wall_ms_median": _median(clean),
        "instrumented_wall_ms_median": _median(instrumented),
        "python": None,
        "dynamic_loader": None,
        "notes": [],
    }

    if any(import_runs):
        per_module: dict[str, dict[str, list[int]]] = {}
        per_package: dict[str, list[int]] = {}
        totals = []
        for rows in import_runs:
            run_modules: dict[str, list[int]] = {}
            run_packages: dict[str, int] = {}
            for row in rows:
                entry = run_modules.setdefault(row["module"], [0, 0, row["depth"]])
                entry[0] += row["self_us"]
                entry[1] += row["cumulative_us"]
                package = row["module"].split(".")[0]
                run_packages[package] = run_packages.get(package, 0) + row["self_us"]
            for module, (self_us, cum_us, depth) in run_modules.items():
                slot = per_module.setdefault(module, {"self": [], "cum": [], "depth": [depth]})
                slot["self"].append(self_us)
                slot["cum"].append(cum_us)
            for package, self_us in run_packages.items():
                per_package.setdefault(package, []).append(self_us)
            totals.append(sum(row["self_us"] for row in rows))

        def ms(values: list[int]) -> float:
            # A module missing from some runs counts as 0 there.
            padded = values + [0] * (len(import_runs) - len(values))
            return round(statistics.median(padded) / 1000.0, 3)

        top_level = sorted(((m, ms(s["cum"])) for m, s in per_module.items() if s["depth"][0] == 0),
                           key=lambda item: item[1], reverse=True)
        packages = sorted(((p, ms(v)) for p, v in per_package.items()), key=lambda item: item[1], reverse=True)
        import_ms = round(statistics.median(totals) / 1000.0, 3)
        report["python"] = {
            "interpreter": python_interpreter(argv, cwd),
            "import_ms_median": import_ms,
            "modules_imported_median": int(statistics.median(len(rows) for rows in import_runs)),
            "top_level_imports_by_cumulative_ms": [{"module": m, "cumulative_ms": v} for m, v in top_level[:top]],
            "packages_by_self_ms": [{"package": p, "self_ms": v} for p, v in packages[:top]],
        }
        interpreter = report["python"]["interpreter"]
        if interpreter:
            floor = []
            for _ in range(repeat):
                wall, _, _ = _run([interpreter, "-c", "pass"], cwd=cwd, env=base_env, timeout_s=timeout_s,
                                  stdin_path=None)
                floor.append(wall)
            report["python"]["interpreter_floor_ms_median"] = _median(floor)
        if report["instrumented_wall_ms_median"]:
            share = import_ms / report["instrumented_wall_ms_median"]
            report["python"]["import_share_of_instrumented_wall"] = round(share, 3)
            if share > 0.3:
                report["notes"].append(
                    f"Imports take {100 * share:.0f}% of the (instrumented) run. Defer heavy imports into the "
                    "functions that need them, drop unused ones, or avoid importing a package's top level "
                    "for one submodule.")
        # Every Python process imports `encodings` once at startup.
        if any(sum(1 for r in rows if r["module"] == "encodings") > 1 for rows in import_runs):
            report["notes"].append("More than one Python process reported imports (subprocesses); "
                                   "figures are summed across them.")

    records = [run[0] for run in loader_runs if run]
    if records:
        report["dynamic_loader"] = {
            "processes_per_run_median": int(statistics.median(len(run) for run in loader_runs)),
            "total_cycles_median": int(statistics.median(r["total_cycles"] for r in records)),
            "relocation_cycles_median": int(statistics.median(r.get("relocation_cycles", 0) for r in records)),
            "load_cycles_median": int(statistics.median(r.get("load_cycles", 0) for r in records)),
            "relocations_median": int(statistics.median(r.get("relocations", 0) for r in records)),
            "unit": "TSC cycles, first process of each run",
        }
    elif os.uname().sysname == "Linux":
        report["notes"].append("No dynamic-loader statistics (static binary, setuid, or a non-glibc libc).")
    if exit_codes != {0}:
        report["notes"].append(f"The command exited with {sorted(exit_codes)}; startup figures may describe an "
                               "error path.")
    return report


def render_startup(report: dict[str, Any]) -> str:
    lines = [f"# Startup analysis: `{' '.join(report['command'])}`", "",
             f"- **Wall time (clean runs, median of {report['repeat']}):** {report['wall_ms_median']} ms",
             f"- **Wall time with import/loader tracing:** {report['instrumented_wall_ms_median']} ms"]
    py = report.get("python")
    if py:
        lines.append(f"- **Python imports:** {py['import_ms_median']} ms over {py['modules_imported_median']} modules"
                     + (f" ({100 * py['import_share_of_instrumented_wall']:.0f}% of the traced run)"
                        if py.get("import_share_of_instrumented_wall") is not None else ""))
        if py.get("interpreter_floor_ms_median") is not None:
            lines.append(f"- **Interpreter floor (`{py['interpreter']} -c pass`):** "
                         f"{py['interpreter_floor_ms_median']} ms")
        lines += ["", "## Top-level imports by cumulative time", "| Module | ms |", "|---|---:|"]
        lines += [f"| `{row['module']}` | {row['cumulative_ms']} |" for row in py["top_level_imports_by_cumulative_ms"]]
        lines += ["", "## Packages by own import time (non-overlapping)", "| Package | ms |", "|---|---:|"]
        lines += [f"| `{row['package']}` | {row['self_ms']} |" for row in py["packages_by_self_ms"]]
    loader = report.get("dynamic_loader")
    if loader:
        lines += ["", "## Dynamic loader (glibc `LD_DEBUG=statistics`)",
                  f"- Total {loader['total_cycles_median']:,} cycles; relocation {loader['relocation_cycles_median']:,}; "
                  f"loading objects {loader['load_cycles_median']:,}; {loader['relocations_median']:,} relocations "
                  f"({loader['unit']})."]
    if report.get("notes"):
        lines += ["", "## Notes"] + [f"- {note}" for note in report["notes"]]
    return "\n".join(lines) + "\n"
