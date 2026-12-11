"""Deterministic instruction, branch and cache simulation with Valgrind Cachegrind.

Cachegrind executes the workload on a synthetic CPU and counts every executed
instruction (`Ir`), data read/write (`Dr`/`Dw`), conditional/indirect branch
(`Bc`/`Bi`) and their simulated mispredictions (`Bcm`/`Bim`), plus misses in a
simulated first-level and last-level cache, per function and per source line.

Why it belongs in CPU X-Ray: many Linux hosts (most VMs) expose no hardware PMU,
so neither cycles nor branch-miss/cache-miss events can be measured. Instruction
counts are exact and nearly noise-free for deterministic fixed-work commands,
which makes them a useful complementary candidate screen.

Limitations are deliberate and explicit: the branch predictor and caches are
simple models (no prefetchers, no modern TAGE-class predictor, LL modeled as
inclusive), timing is not simulated, and Valgrind does not support AVX-512, so
binaries built for AVX-512 targets cannot run under it. Simulation results are
diagnostic evidence, never release-timing acceptance.
"""
from __future__ import annotations

import collections
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any

EVENT_ORDER = ("Ir", "I1mr", "ILmr", "Dr", "D1mr", "DLmr", "Dw", "D1mw", "DLmw", "Bc", "Bcm", "Bi", "Bim")

LIMITATIONS = [
    "Cachegrind simulates a simple cache hierarchy (no hardware prefetchers; LL modeled as inclusive) and a "
    "simple branch predictor; miss and mispredict counts are model outputs, not hardware events.",
    "Instruction counts are exact for this execution, but no timing, latency, port pressure or frequency is simulated.",
    "Valgrind does not support AVX-512; workloads must avoid AVX-512 code paths to run under simulation.",
    "Commands must perform fixed work (not duration-limited loops) for counts to be comparable.",
    "Simulation is diagnostic evidence; it never satisfies release-timing acceptance gates.",
]


@dataclass
class SimulationRow:
    function: str
    file: str
    line: int | None
    events: dict[str, int]
    derived: dict[str, float | None] = field(default_factory=dict)


@dataclass
class SimulationReport:
    available: bool
    command: list[str]
    unavailable_reason: str = ""
    exit_code: int | None = None
    cache_config: list[str] = field(default_factory=list)
    totals: dict[str, int] = field(default_factory=dict)
    derived: dict[str, float | None] = field(default_factory=dict)
    functions: list[SimulationRow] = field(default_factory=list)
    lines: dict[str, list[SimulationRow]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=lambda: list(LIMITATIONS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_valgrind() -> str | None:
    return shutil.which("valgrind")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def derive(events: dict[str, int]) -> dict[str, float | None]:
    get = lambda name: int(events.get(name, 0))
    data = get("Dr") + get("Dw")
    return {
        "branch_mispredict_rate": _ratio(get("Bcm"), get("Bc")),
        "indirect_mispredict_rate": _ratio(get("Bim"), get("Bi")),
        "d1_miss_rate": _ratio(get("D1mr") + get("D1mw"), data),
        "ll_miss_rate": _ratio(get("DLmr") + get("DLmw"), data),
        "i1_miss_rate": _ratio(get("I1mr"), get("Ir")),
        "mispredicts_per_kilo_instruction": (1000.0 * (get("Bcm") + get("Bim")) / get("Ir")) if get("Ir") else None,
        "d1_misses_per_kilo_instruction": (1000.0 * (get("D1mr") + get("D1mw")) / get("Ir")) if get("Ir") else None,
    }


def parse_cachegrind_output(text: str) -> tuple[list[str], dict[str, int], dict[tuple[str, str], dict[str, int]],
                                                 dict[tuple[str, str, int], dict[str, int]], list[str]]:
    """Parse a cachegrind.out file into totals, per-function and per-line event counts."""
    events: list[str] = []
    descriptions: list[str] = []
    functions: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    lines: dict[tuple[str, str, int], collections.Counter] = collections.defaultdict(collections.Counter)
    summary: dict[str, int] = {}
    current_file, current_fn = "???", "???"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("desc:"):
            descriptions.append(line[5:].strip())
        elif line.startswith("events:"):
            events = line.split()[1:]
        elif line.startswith("fl="):
            current_file = line[3:]
        elif line.startswith("fn="):
            current_fn = line[3:]
        elif line.startswith("summary:"):
            values = line.split()[1:]
            summary = {name: int(value) for name, value in zip(events, values)}
        elif line[0].isdigit():
            fields = line.split()
            number = int(fields[0])
            counts = {name: int(value) for name, value in zip(events, fields[1:])}
            functions[(current_fn, current_file)].update(counts)
            lines[(current_fn, current_file, number)].update(counts)
    if not summary:
        totals: collections.Counter = collections.Counter()
        for counts in functions.values():
            totals.update(counts)
        summary = dict(totals)
    return events, summary, {k: dict(v) for k, v in functions.items()}, {k: dict(v) for k, v in lines.items()}, descriptions


def simulate_command(argv: list[str], *, cwd: str | Path | None = None, top_k: int = 15,
                     timeout_s: float = 3600.0, cache_sim: bool = True, branch_sim: bool = True,
                     stdin_path: str | Path | None = None,
                     clean_outputs: list[Path] | None = None) -> SimulationReport:
    """Run `argv` once under Cachegrind and rank functions/lines by simulated events.

    `stdin_path` feeds the workload a regular file (no final symlink); otherwise
    stdin is /dev/null, as for timed runs. `clean_outputs` are removed before the
    run so an output-writing workload starts from the same state as timed runs.
    """
    report = SimulationReport(available=False, command=list(argv))
    valgrind = find_valgrind()
    if valgrind is None:
        report.unavailable_reason = "valgrind is not installed (apt install valgrind)"
        return report
    with tempfile.TemporaryDirectory(prefix="cpu-xray-cachegrind-") as temporary:
        output = Path(temporary) / "cachegrind.out"
        command = [valgrind, "--tool=cachegrind", f"--cache-sim={'yes' if cache_sim else 'no'}",
                   f"--branch-sim={'yes' if branch_sim else 'no'}", f"--cachegrind-out-file={output}", "--", *argv]
        if clean_outputs:
            from .profiler import safe_unlink_regular

            for path in clean_outputs:
                safe_unlink_regular(path)
        stdin_handle = None
        try:
            if stdin_path is not None:
                fd = os.open(str(Path(stdin_path).absolute()), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0))
                stdin_handle = os.fdopen(fd, "rb")
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(f"stdin is not a regular file: {stdin_path}")
                os.set_blocking(fd, True)
            result = subprocess.run(command, cwd=str(cwd) if cwd is not None else None, capture_output=True,
                                    text=True, timeout=timeout_s,
                                    stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            report.unavailable_reason = f"simulation exceeded {timeout_s:g}s"
            return report
        except OSError as error:
            report.unavailable_reason = f"valgrind failed to start: {error}"
            return report
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
        report.exit_code = result.returncode
        for message in result.stderr.splitlines():
            if "warning" in message.lower() or "unhandled instruction" in message.lower():
                report.warnings.append(message.strip("= ").strip())
        if not output.exists():
            report.unavailable_reason = f"cachegrind wrote no output (exit {result.returncode}): {result.stderr.strip()[-400:]}"
            return report
        _, totals, functions, lines, descriptions = parse_cachegrind_output(output.read_text(errors="replace"))
    if result.returncode != 0:
        report.unavailable_reason = f"workload exited with code {result.returncode} under valgrind"
        if result.returncode == -4 or "unhandled instruction" in result.stderr.lower() \
                or "illegal opcode" in result.stderr.lower():
            report.unavailable_reason += (
                " (SIGILL / unhandled instruction. If Valgrind reported an unhandled instruction, the "
                "binary likely uses AVX-512, which Valgrind cannot execute: rebuild for a simulation "
                "target without it, e.g. C/C++ -march=x86-64-v3, Rust RUSTFLAGS='-C "
                "target-cpu=x86-64-v3', Zig -Dcpu=x86_64_v3, and time the native build separately. "
                "Otherwise the program itself trapped: ud2, __builtin_trap, a sanitizer in trap mode or "
                "a Rust abort)")
        report.warnings.append("Counts from a failed run are retained for diagnosis but are not comparable.")
    report.available = result.returncode == 0
    report.cache_config = descriptions
    report.totals = {name: totals.get(name, 0) for name in EVENT_ORDER if name in totals}
    report.derived = derive(report.totals)
    total_ir = report.totals.get("Ir", 0)
    ranked = sorted(functions.items(), key=lambda item: item[1].get("Ir", 0), reverse=True)[:top_k]
    for (function, filename), counts in ranked:
        derived = derive(counts)
        derived["ir_share"] = _ratio(counts.get("Ir", 0), total_ir)
        report.functions.append(SimulationRow(function, filename, None, counts, derived))
    for key, metric in (("by_instructions", "Ir"), ("by_branch_mispredicts", "Bcm"),
                        ("by_d1_read_misses", "D1mr"), ("by_ll_misses", "DLmr")):
        ranked_lines = sorted(lines.items(), key=lambda item: item[1].get(metric, 0), reverse=True)[:top_k]
        report.lines[key] = [SimulationRow(function, filename, number, counts, derive(counts))
                             for (function, filename, number), counts in ranked_lines if counts.get(metric, 0)]
    return report


def compare_simulations(base: SimulationReport, cand: SimulationReport, *, top_k: int = 15) -> dict[str, Any]:
    """Event ratios (candidate / baseline) and the functions whose counts moved most."""
    result: dict[str, Any] = {
        "available": base.available and cand.available,
        "baseline": {"command": base.command, "totals": base.totals, "derived": base.derived,
                     "unavailable_reason": base.unavailable_reason},
        "candidate": {"command": cand.command, "totals": cand.totals, "derived": cand.derived,
                      "unavailable_reason": cand.unavailable_reason},
        "limitations": LIMITATIONS + [
            "A lower instruction count is not a speedup: memory stalls, dependency chains and "
            "mispredictions dominate many kernels. Confirm with release timing (abba).",
        ],
    }
    if not result["available"]:
        return result
    result["ratios_cand_over_base"] = {
        name: (cand.totals.get(name, 0) / base.totals[name]) if base.totals.get(name) else None
        for name in EVENT_ORDER if name in base.totals or name in cand.totals
    }
    # Baseline and candidate are usually built in different trees: match rows by
    # function plus the last two source-path components, not the absolute path.
    def keyed(rows: list[SimulationRow]) -> dict[tuple[str, str], dict[str, int]]:
        out: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
        for row in rows:
            tail = "/".join(Path(os.path.normpath(row.file)).parts[-2:])
            out[(row.function, tail)].update(row.events)
        return {key: dict(value) for key, value in out.items()}

    base_fn, cand_fn = keyed(base.functions), keyed(cand.functions)
    deltas = []
    for key in set(base_fn) | set(cand_fn):
        before, after = base_fn.get(key, {}), cand_fn.get(key, {})
        deltas.append({"function": key[0], "file": key[1],
                       "ir_delta": after.get("Ir", 0) - before.get("Ir", 0),
                       "bcm_delta": after.get("Bcm", 0) - before.get("Bcm", 0),
                       "d1mr_delta": after.get("D1mr", 0) - before.get("D1mr", 0),
                       "complete": key in base_fn and key in cand_fn})
    deltas.sort(key=lambda item: abs(item["ir_delta"]), reverse=True)
    result["function_deltas"] = deltas[:top_k]
    result["function_delta_scope"] = ("Only functions in each run's top list are compared; absent rows are not zero. "
                                      "Rows match by function and the last two source-path components.")
    return result


def _display_file(path: str) -> str:
    """Short but unambiguous source name: `engine/general_purpose/mod.rs`,
    with toolchain-library sources (Rust core/std, C++ STL, Zig std) marked."""
    from .linux_perf import _is_library_source

    parts = Path(os.path.normpath(path)).parts if path else ()
    tail = "/".join(parts[-3:]) if parts else "?"
    return f"[lib] {tail}" if _is_library_source(path) else tail


def render_simulation(report: SimulationReport, *, top_k: int = 15) -> str:
    out = [f"=== CPU X-RAY CACHEGRIND SIMULATION: {' '.join(report.command)} ==="]
    if not report.available:
        out.append(f"UNAVAILABLE: {report.unavailable_reason}")
    for warning in report.warnings:
        out.append(f"WARNING: {warning}")
    for line in report.cache_config:
        out.append(f"Simulated {line}")
    if report.totals:
        t, d = report.totals, report.derived
        pct = lambda value: f"{100 * value:.2f}%" if value is not None else "n/a"
        out.append(f"Totals: Ir={t.get('Ir', 0):,}  Dr={t.get('Dr', 0):,}  Dw={t.get('Dw', 0):,}  "
                   f"Bc={t.get('Bc', 0):,}  Bi={t.get('Bi', 0):,}")
        out.append(f"Model rates: cond-mispredict={pct(d.get('branch_mispredict_rate'))}  "
                   f"indirect-mispredict={pct(d.get('indirect_mispredict_rate'))}  "
                   f"D1-miss={pct(d.get('d1_miss_rate'))}  LL-miss={pct(d.get('ll_miss_rate'))}")
        out.append("\n| Rank | Ir share | Ir | Cond mispredict | D1 miss | Function | File |")
        out.append("|---:|---:|---:|---:|---:|---|---|")
        for rank, row in enumerate(report.functions[:top_k], 1):
            out.append(f"| {rank} | {pct(row.derived.get('ir_share'))} | {row.events.get('Ir', 0):,} | "
                       f"{pct(row.derived.get('branch_mispredict_rate'))} | {pct(row.derived.get('d1_miss_rate'))} | "
                       f"`{row.function}` | `{_display_file(row.file)}` |")
        for key, title in (("by_branch_mispredicts", "Source lines by simulated conditional mispredicts"),
                           ("by_d1_read_misses", "Source lines by simulated D1 read misses")):
            rows = report.lines.get(key, [])[:min(top_k, 8)]
            if rows:
                out.append(f"\n{title}:")
                for row in rows:
                    out.append(f"  {_display_file(row.file)}:{row.line} ({row.function}): Bcm={row.events.get('Bcm', 0):,}/"
                               f"Bc={row.events.get('Bc', 0):,}  D1mr={row.events.get('D1mr', 0):,}/"
                               f"Dr={row.events.get('Dr', 0):,}")
    out.append("\nLimitations: " + " ".join(report.limitations))
    return "\n".join(out)


def render_comparison(result: dict[str, Any]) -> str:
    """Human-readable `simulate --base/--cand` report."""
    out = ["=== CPU X-RAY CACHEGRIND COMPARISON (candidate / baseline) ==="]
    for side in ("baseline", "candidate"):
        info = result.get(side, {})
        out.append(f"{side.capitalize()}: {' '.join(info.get('command') or [])}")
        if info.get("unavailable_reason"):
            out.append(f"  UNAVAILABLE: {info['unavailable_reason']}")
    if not result.get("available"):
        return "\n".join(out)
    base, cand = result["baseline"]["totals"], result["candidate"]["totals"]
    ratios = result.get("ratios_cand_over_base", {})
    labels = {"Ir": "instructions", "Dr": "data reads", "Dw": "data writes", "D1mr": "D1 read misses",
              "DLmr": "LL read misses", "Bc": "cond. branches", "Bcm": "cond. mispredicts",
              "Bi": "indirect branches", "Bim": "indirect mispredicts", "I1mr": "I1 misses"}
    out.append("\n| Event | Baseline | Candidate | Cand/Base |")
    out.append("|---|---:|---:|---:|")
    for event, label in labels.items():
        if event in base and event in cand:
            ratio = ratios.get(event)
            out.append(f"| {label} ({event}) | {base[event]:,} | {cand[event]:,} | "
                       f"{f'{ratio:.3f}x' if ratio is not None else 'n/a'} |")
    deltas = result.get("function_deltas") or []
    if deltas:
        out.append("\nLargest per-function instruction moves (physical function, inlined source file):")
        out.append("| Ir delta | Bcm delta | D1mr delta | Function | File |")
        out.append("|---:|---:|---:|---|---|")
        for row in deltas:
            out.append(f"| {row['ir_delta']:+,} | {row['bcm_delta']:+,} | {row['d1mr_delta']:+,} | "
                       f"`{row['function']}` | `{row['file']}` |")
        out.append(result.get("function_delta_scope", ""))
        if any(not row.get("complete", True) for row in deltas):
            out.append("Rows that appear in only one run usually mean inlining changed: compare totals, not single rows.")
    out.append("\nLimitations: " + " ".join(result.get("limitations", [])))
    return "\n".join(out)

