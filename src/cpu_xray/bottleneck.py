"""Measured bottleneck evidence for a workload on Linux: what the core waited for,
where branches were mispredicted, and what the release binary's hot code contains.

`hunt` used to infer the regime from a synthetic clang rebuild of one function.
That model cannot see mispredictions or cache misses, and it describes another
compiler's code when the project is built with GCC. This module looks at the
frozen release binary itself:

* `perf stat` top-down slots (Intel Ice Lake and newer) and miss counters;
* the source lines that retire the most mispredicted branches;
* instruction idioms around the sampled hot addresses, such as SSE2 emulation of
  a 32-bit vector multiply.

Everything here is advisory. Nothing in it feeds an acceptance gate, and every
failure degrades to "unavailable" with a reason.
"""
from __future__ import annotations

import bisect
import collections
import functools
import os
import platform
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any

from .profiler import safe_unlink_regular
from .sinks import stdout_sink

_TOPDOWN = ("topdown-retiring", "topdown-bad-spec", "topdown-fe-bound", "topdown-be-bound")
_COUNTERS = ("cycles", "instructions", "branch-misses", "machine_clears.count")
# Cycles with no uop executed while a load was outstanding past the named level.
_INTEL_STALLS = ("cycle_activity.stalls_l2_miss", "cycle_activity.stalls_l3_miss")

# Shares of issue slots above which a category is worth naming. Bad speculation
# is lower because even 10% of slots is usually a few hard branches.
_BAD_SPEC_SHARE = 0.15
_FRONTEND_SHARE = 0.20
_BACKEND_SHARE = 0.35
_STALL_SHARE = 0.10

# An idiom counts for a sampled address when both are in the same innermost loop,
# or, outside loops of a sensible size, within this many instructions.
_IDIOM_WINDOW = 10
_MAX_LOOP_INSTRUCTIONS = 200
_MIN_IDIOM_SHARE = 0.03

# Below these, startup and the dynamic loader dominate and advice would describe them.
_MIN_CYCLES = 50_000_000
_MIN_SAMPLES = 100
# Code advice needs most of the time to be in the executable that was disassembled.
_MIN_EXECUTABLE_SHARE = 0.5
_MIN_BRANCH_MPKI = 1.0

_MAX_FUNCTIONS = 20
_MAX_FUNCTION_BYTES = 1 << 20
_MAX_STRIPPED_BYTES = 8 << 20

_INSTRUCTION_RE = re.compile(r"^\s*([0-9a-f]+):\s+([a-z][\w.]*)\s*([^#<]*)")
_SYMBOL_RE = re.compile(r"^([0-9a-f]+) <(.+)>:\s*$")


def _run_workload(command: list[str], *, cwd: str | Path | None, stdin_path: str | None,
                  timeout_s: float, clean_outputs: list[Path] | None) -> tuple[int, str]:
    """Run perf around the workload in its own process group; return (exit, stderr).

    stderr goes to a file, not a pipe: a helper process that outlives the workload
    would hold a pipe open and turn a finished run into a timeout.
    """
    from .linux_perf import _open_regular_stdin

    for path in clean_outputs or []:
        safe_unlink_regular(path)
    stdin = _open_regular_stdin(stdin_path) if stdin_path is not None else None
    with tempfile.TemporaryFile(prefix="cpu-xray-stderr-") as errors:
        try:
            with stdout_sink() as sink:
                proc = subprocess.Popen(command, cwd=str(cwd) if cwd is not None else None,
                                        stdin=stdin if stdin is not None else subprocess.DEVNULL,
                                        stdout=sink, stderr=errors, start_new_session=True)
        finally:
            if stdin is not None:
                stdin.close()
        try:
            proc.wait(timeout=timeout_s)
        finally:
            try:  # the group outlives perf when the workload was still running
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        errors.seek(0)
        return proc.returncode, errors.read(65536).decode(errors="replace")


def parse_perf_stat(text: str) -> dict[str, float]:
    """Parse `perf stat -x,` rows. Events that were not counted, or were scaled up
    from a small part of the run, are left out. On hybrid Intel CPUs only the
    P-core rows are used, because the two core types count slots differently."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) < 5:
            continue
        name = re.sub(r":[a-zA-Z]+$", "", fields[2])
        hybrid = re.fullmatch(r"cpu_(core|atom)/([^/]+)/[a-zA-Z]*", name)
        if hybrid:
            if hybrid.group(1) == "atom":
                continue
            name = hybrid.group(2)
        try:
            value, running = float(fields[0]), float(fields[4])
        except ValueError:  # <not counted>, <not supported>
            continue
        if name and running >= 50.0:
            values[name] = value
    return values


@functools.lru_cache(maxsize=4)
def _supported_events(perf: str, user_only: bool) -> tuple[str, ...]:
    """Events this perf and CPU accept. An unknown name fails a whole `perf stat`."""
    suffix = ":u" if user_only else ""

    def accepted(names: tuple[str, ...]) -> bool:
        try:
            result = subprocess.run(
                [perf, "stat", "-x,", "-e", ",".join(name + suffix for name in names), "--", "true"],
                capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode == 0 and "<not supported>" not in result.stderr

    if not accepted(("cycles",)):
        return ()
    supported: list[str] = [name for name in _COUNTERS if accepted((name,))]
    for group in (_TOPDOWN, _INTEL_STALLS):
        if accepted(group):
            supported.extend(group)
    return tuple(supported)


@functools.lru_cache(maxsize=4)
def _precise_branch_misses(perf: str, user_only: bool) -> str | None:
    """A precise mispredict event, or None. A plain interrupt lands dozens of
    instructions late: in practice it named helpers that contain no branch."""
    user = "u" if user_only else ""
    # Not `p` alone: it samples the instruction after, where only 13% were branches.
    event = f"branch-misses:{user}pp"
    with tempfile.TemporaryDirectory(prefix="cpu_xray_probe_") as tmp:
        try:
            result = subprocess.run(
                [perf, "record", "-q", "-e", event, "-o", str(Path(tmp) / "perf.data"), "--", "true"],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
    return event if result.returncode == 0 else None


def summarize_counters(values: dict[str, float]) -> dict[str, Any]:
    """Turn raw counts into shares plus the categories that stand out."""
    summary: dict[str, Any] = {}
    slots = sum(values.get(name, 0.0) for name in _TOPDOWN)
    if slots > 0 and all(name in values for name in _TOPDOWN):
        for name in _TOPDOWN:
            summary[name.removeprefix("topdown-").replace("-", "_") + "_share"] = values[name] / slots
    cycles = values.get("cycles", 0.0)
    if cycles > 0:
        for name, key in zip(_INTEL_STALLS, ("l2_miss_stall_share", "l3_miss_stall_share")):
            if name in values:
                summary[key] = values[name] / cycles
    instructions = values.get("instructions", 0.0)
    if instructions > 0 and "branch-misses" in values:
        summary["branch_mpki"] = values["branch-misses"] / instructions * 1000.0
    if instructions > 0 and "machine_clears.count" in values:
        summary["clear_mpki"] = values["machine_clears.count"] / instructions * 1000.0
    return summary


def counter_advice(summary: dict[str, Any]) -> list[str]:
    advice: list[str] = []
    stalls = summary.get("l2_miss_stall_share")
    mispredicts = summary.get("branch_mpki")  # None when it was not counted
    bad_speculation = summary.get("bad_spec_share", 0.0) >= _BAD_SPEC_SHARE
    clears = summary.get("clear_mpki")  # None when it was not counted
    if clears is not None:
        machine_clears = clears >= _MIN_BRANCH_MPKI and clears >= 0.5 * (mispredicts or 0.0)
        cause = f"{clears:.1f} machine clears per 1000 instructions"
    else:
        machine_clears = bad_speculation and mispredicts is not None and mispredicts < _MIN_BRANCH_MPKI
        cause = (f"{summary.get('bad_spec_share', 0.0):.0%} of slots are bad speculation with few mispredicted "
                 "branches, which suggests machine clears")
    if machine_clears:
        advice.append(
            f"{cause}: look for threads writing to the same cache line, or loads that overtake a conflicting store."
            + (" The L2 stalls may then be coherence misses, which prefetching does not help."
               if stalls is not None and stalls >= _STALL_SHARE else ""))
    elif stalls is not None and stalls >= _STALL_SHARE:
        advice.append(
            f"{stalls:.0%} of cycles are stalled on loads that missed L2: prefetching addresses that are "
            "already computable, or a smaller table, can recover part of that. Cheaper instructions cannot.")
    elif summary.get("be_bound_share", 0.0) >= _BACKEND_SHARE and stalls is not None:
        advice.append(
            f"{summary['be_bound_share']:.0%} of slots wait on the back end but only {stalls:.0%} of cycles on "
            "L2 misses: look for dependency chains, L1 latency and port limits. Prefetching is unlikely to help.")
    if bad_speculation and not machine_clears and (mispredicts or 0.0) >= _MIN_BRANCH_MPKI:
        advice.append(
            f"{summary['bad_spec_share']:.0%} of slots are lost to bad speculation, with {mispredicts:.1f} "
            "mispredicted branches per 1000 instructions. "
            "Do not make a branch branchless when its result feeds the loop's own cursor or the next lookup: a "
            "predicted branch lets the next pass start early, a select makes it wait for the load.")
    if summary.get("fe_bound_share", 0.0) >= _FRONTEND_SHARE:
        advice.append(
            f"{summary['fe_bound_share']:.0%} of slots starve on instruction fetch or decode: "
            "check code size, inlining and hot/cold layout.")
    return advice


def host_has_avx(cpuinfo: Path = Path("/proc/cpuinfo")) -> bool:
    """From the running CPU, so it also works for CPUs without a profile."""
    try:
        return re.search(r"^flags\s*:.*\bavx\b", cpuinfo.read_text(), re.MULTILINE) is not None
    except OSError:
        return False


def recorded_compiler(exe: Path) -> str | None:
    """The compiler family named in the ELF `.comment` section. Several can be
    present (GCC builds the startup objects), so rustc wins over clang over GCC."""
    from .ir_asm_analyzer import _find_llvm_tool

    tool = _find_llvm_tool("llvm-readelf")
    if not tool:
        return None
    try:
        result = subprocess.run([tool, "-p", ".comment", str(exe)], capture_output=True, text=True,
                                errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for marker, name in (("rustc version", "rustc"), ("clang version", "clang"), ("GCC: (", "gcc")):
        if marker in result.stdout:
            return name
    return None


class _Disassembly:
    """Address-ordered instructions of the sampled functions, with loops per function."""

    def __init__(self, text: str):
        rows: dict[int, tuple[str, str, str]] = {}
        symbol = "?"
        for line in text.splitlines():
            match = _INSTRUCTION_RE.match(line)
            if match:
                rows.setdefault(int(match.group(1), 16), (match.group(2), match.group(3).strip(), symbol))
                continue
            match = _SYMBOL_RE.match(line)
            if match:
                symbol = match.group(2)
        self.addresses = sorted(rows)
        self.mnemonics = [rows[a][0] for a in self.addresses]
        self.operands = [rows[a][1] for a in self.addresses]
        self.symbols = [rows[a][2] for a in self.addresses]
        self.loops = self._find_loops()

    def _find_loops(self) -> dict[str, list[tuple[int, int]]]:
        """(first, last) instruction positions of backward jumps, by function."""
        where = {address: position for position, address in enumerate(self.addresses)}
        loops: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for position, mnemonic in enumerate(self.mnemonics):
            if not mnemonic.startswith("j"):
                continue
            target = re.match(r"(?:0x)?([0-9a-f]+)\b", self.operands[position])
            start = where.get(int(target.group(1), 16)) if target else None
            if (start is not None and start <= position and position - start < _MAX_LOOP_INSTRUCTIONS
                    and self.symbols[start] == self.symbols[position]):
                loops[self.symbols[position]].append((start, position))
        return loops

    def innermost_loop(self, position: int) -> tuple[int, int] | None:
        around = [loop for loop in self.loops.get(self.symbols[position], ()) if loop[0] <= position <= loop[1]]
        return min(around, key=lambda loop: loop[1] - loop[0]) if around else None

    def index(self, address: int) -> int | None:
        """The instruction containing `address`."""
        position = bisect.bisect_right(self.addresses, address) - 1
        if position < 0 or address - self.addresses[position] > 15:
            return None
        return position


def _emulated_multiply_at(code: _Disassembly, position: int) -> bool:
    """SSE2 has no 32-bit low multiply, so compilers build one from two `pmuludq`
    (even and odd lanes) and keep the LOW half of each product. Keeping the high
    half is division by a constant or a fixed-point multiply, and keeping or
    summing whole products is a widening multiply; the advice for low multiplies
    does not apply to those, so neither may match."""
    symbol = code.symbols[position]
    loop = code.innermost_loop(position)
    low, high = ((loop[0], loop[1] + 1) if loop
                 else (max(0, position - _IDIOM_WINDOW), position + _IDIOM_WINDOW + 1))
    multiplies = low_halves = 0
    products: set[str] = set()  # registers holding an unshuffled 64-bit product
    for mnemonic, operands, owner in zip(code.mnemonics[low:high], code.operands[low:high], code.symbols[low:high]):
        if owner != symbol:
            continue
        shuffle = re.match(r"\$(0x[0-9a-f]+)", operands) if mnemonic in ("pshufd", "shufps") else None
        control = int(shuffle.group(1), 16) if shuffle else None
        registers = re.findall(r"%xmm\d+", operands)
        # Only shuffles of a product count: the loop may also narrow other data.
        if mnemonic == "pmuludq":
            multiplies += 1
        elif (mnemonic, control) in (("pshufd", 0x08), ("pshufd", 0xE8)):
            low_halves += bool(registers) and registers[0] in products
        elif (mnemonic, control) == ("shufps", 0x88):
            low_halves += 2 * (len(registers) == 2 and products.issuperset(registers))
        elif (mnemonic, control) == ("pshufd", 0xF5) and registers and registers[0] in products:
            return False  # the odd lanes of a product are its high halves
        elif (mnemonic, control) in (("pshufd", 0x0D), ("pshufd", 0xED), ("shufps", 0xDD)):
            return False
        if not registers:
            continue
        target = registers[-1]  # AT&T order: the destination comes last
        if mnemonic == "pmuludq":
            products.add(target)
        elif mnemonic in ("psrlq", "psllq", "psrldq", "pslldq"):
            # Shifting a product extracts its high half (or builds a 64-bit
            # multiply). Shifting an input only selects the odd lanes.
            if target in products:
                return False
        elif mnemonic.startswith("mov") and len(registers) == 2 and registers[0] in products:
            products.add(target)
        elif not operands.endswith(")"):  # not a store
            products.discard(target)
    return multiplies >= 2 and low_halves >= 2


def _uses_modern_isa(mnemonic: str, operands: str) -> bool:
    """An instruction outside baseline x86-64: VEX/EVEX vector code or BMI."""
    return ((mnemonic.startswith("v") and "mm" in operands)
            or mnemonic.rstrip("lq") in ("shrx", "shlx", "sarx", "rorx", "mulx", "andn", "bzhi", "pext", "pdep", "blsr",
                                             "blsi", "blsmsk", "bextr"))


def scan_hot_code(code: _Disassembly, weights: dict[int, int], total: int) -> dict[str, Any]:
    """Weigh instruction idioms by the sampled cycles that landed in or beside them."""
    emulated: collections.Counter = collections.Counter()
    matched = 0
    functions: set[str] = set()
    for address, weight in weights.items():
        position = code.index(address)
        if position is None:
            continue
        matched += weight
        functions.add(code.symbols[position])
        if _emulated_multiply_at(code, position):
            emulated[code.symbols[position]] += weight
    hot = [(mnemonic, operands) for mnemonic, operands, symbol in zip(code.mnemonics, code.operands, code.symbols)
           if symbol in functions]
    result: dict[str, Any] = {
        # An AVX build encodes every xmm instruction as VEX, so a legacy one is evidence.
        "legacy_sse": any("%xmm" in operands and not mnemonic.startswith("v") for mnemonic, operands in hot),
        "executable_share": matched / total if total else 0.0,
        "beyond_baseline": any(_uses_modern_isa(mnemonic, operands) for mnemonic, operands in hot),
    }
    emulated_total = sum(emulated.values())
    if total and emulated_total / total >= _MIN_IDIOM_SHARE:
        result["emulated_multiply"] = {
            "share": emulated_total / total, "function": emulated.most_common(1)[0][0]}
    return result


def code_advice(scan: dict[str, Any], *, cpu_has_avx: bool) -> list[str]:
    advice: list[str] = []
    emulated = scan.get("emulated_multiply")
    if emulated:
        advice.append(
            f"{emulated['share']:.0%} of sampled cycles are in `{emulated['function']}`, in SSE2 code that emulates "
            "a 32-bit low multiply (`pmuludq` pairs, then the low halves are shuffled together). If each lane "
            "depends on its own previous value, as in a hash like XXH32, compare it with a scalar build (about 2x "
            "faster there). If the elements are independent, SSE4.1 `pmulld` or AVX2 is the better fix, and scalar "
            "code can be slower.")
    if cpu_has_avx and scan.get("executable_share", 0.0) >= _MIN_EXECUTABLE_SHARE \
            and scan["legacy_sse"] and not scan["beyond_baseline"]:
        advice.append(
            "The sampled functions use legacy SSE and no AVX or BMI instructions, so they were built for baseline "
            "x86-64 (or an old target). "
            "AVX advice in the guardrails then needs a different `-march` or a runtime-dispatched function.")
    return advice


def _binary_tool(name: str) -> str | None:
    from .ir_asm_analyzer import _find_llvm_tool

    return _find_llvm_tool(f"llvm-{name}") or shutil.which(name)


def _function_ranges(exe: Path, weights: dict[int, int]) -> list[tuple[int, int]] | None:
    """Address ranges of the most sampled functions; None when the symbols are stripped."""
    tool = _binary_tool("nm")
    if not tool:
        return None
    listing = subprocess.run([tool, "-S", "-n", "--defined-only", str(exe)], capture_output=True, text=True,
                             errors="replace", timeout=60)
    ranges = sorted({(int(match.group(1), 16), int(match.group(1), 16) + int(match.group(2), 16))
                     for match in re.finditer(r"^([0-9a-f]+) ([0-9a-f]+) [tTwWiu] ", listing.stdout, re.MULTILINE)
                     if int(match.group(2), 16) > 0})
    if not ranges:
        return None
    starts = [start for start, _ in ranges]
    hot: collections.Counter = collections.Counter()
    for address, weight in weights.items():
        position = bisect.bisect_right(starts, address) - 1
        if position >= 0 and address < ranges[position][1]:
            hot[ranges[position]] += weight
    return [bounds for bounds, _ in hot.most_common(_MAX_FUNCTIONS)]


def _disassemble(path: Path, weights: dict[int, int]) -> tuple[_Disassembly | None, str]:
    """Disassemble only what was sampled: a whole large binary takes gigabytes."""
    tool = _binary_tool("objdump")
    if not tool:
        return None, "objdump not found; the hot code was not inspected"
    ranges = _function_ranges(path, weights)
    if ranges is None and path.stat().st_size > _MAX_STRIPPED_BYTES:
        return None, "large binary without symbols; the hot code was not inspected"
    problem = ""
    if ranges is not None and any(end - start > _MAX_FUNCTION_BYTES for start, end in ranges):
        problem = "a sampled function over 1 MiB was not inspected"
        ranges = [(start, end) for start, end in ranges if end - start <= _MAX_FUNCTION_BYTES]
    text = []
    for bounds in ranges if ranges is not None else [None]:
        window = [f"--start-address={bounds[0]:#x}", f"--stop-address={bounds[1]:#x}"] if bounds else []
        result = subprocess.run([tool, "-d", "--no-show-raw-insn", *window, str(path)],
                                capture_output=True, text=True, errors="replace", timeout=60)
        if result.returncode != 0:
            return None, f"objdump failed: {result.stderr.strip()[:200]}"
        text.append(result.stdout)
    return _Disassembly("\n".join(text)), problem


def _addresses_in(samples, mappings, exe: Path, metadata) -> collections.Counter:
    """Sampled event counts (not sample counts) per link-time address."""
    from .linux_perf import _MappingIndex, _object_address, _same_file

    index = _MappingIndex(mappings)
    same: dict[str, bool] = {}
    counts: collections.Counter = collections.Counter()
    for sample in samples:
        if not sample.frames:
            continue
        mapping = index.find(sample.pid, sample.frames[0].ip, sample.time_ns)
        if mapping is None:
            continue
        if mapping.path not in same:
            same[mapping.path] = _same_file(mapping.path, exe)
        if same[mapping.path]:
            address = _object_address(mapping, metadata, sample.frames[0].ip)
            if address is not None:
                counts[address] += sample.period
    return counts


def _frequency(seconds: float) -> int:
    """Aim for about 2000 samples, within rates every kernel's default limit allows."""
    return int(min(20_000, max(1999, 2000 / max(seconds, 0.001))))


def _record(perf: str, event: str, argv: list[str], *, frequency: int, **run: Any):
    from .linux_perf import parse_perf_script, run_perf_script

    with tempfile.TemporaryDirectory(prefix="cpu_xray_bottleneck_") as tmp:
        data = Path(tmp) / "perf.data"
        code, stderr = _run_workload(
            [perf, "record", "-q", "-e", event, "-F", str(frequency), "-o", str(data), "--", *argv], **run)
        if code != 0:
            raise RuntimeError(f"perf record -e {event} exited {code}: {stderr.strip()[:200]}")
        return parse_perf_script(run_perf_script(data))


def _mispredict_sites(counts: collections.Counter, total: int, exe: Path, top_k: int) -> list[dict[str, Any]]:
    from .linux_perf import _inline_project_index, _symbolize

    chains = _symbolize(str(exe), set(counts))
    lines: collections.Counter = collections.Counter()
    for address, count in counts.items():
        frames = chains.get(address)
        if not frames:
            continue
        # A branch inside `core`/`std` is actionable at the project line that inlined it.
        frame = frames[_inline_project_index(frames)]
        if frame.file and frame.file != "??" and frame.line:
            lines[(frame.function, frame.file, frame.line)] += count
    return [{"function": function, "source": f"{file}:{line}", "share": count / total}
            for (function, file, line), count in lines.most_common(top_k) if count / total >= 0.03]


def measure_bottleneck(argv: list[str], *, exe: Path, cwd: str | Path | None = None,
                       stdin_path: str | None = None, clean_outputs: list[Path] | None = None,
                       timeout_s: float = 120.0, cpu_has_avx: bool = False) -> dict[str, Any]:
    """Run the workload three times under perf and describe what limits it."""
    if platform.system() != "Linux":
        return {"available": False, "reason": "measured bottleneck evidence is Linux-only"}
    from .linux_perf import find_perf, perf_capabilities
    from .sampled_code import _read_image

    perf = find_perf()
    if perf is None:
        return {"available": False, "reason": "perf not found"}
    caps = perf_capabilities(perf)
    if not caps["hardware_cycles"]:
        return {"available": False, "reason": "no hardware counters on this host"}
    suffix = ":u" if caps["user_only"] else ""
    run: dict[str, Any] = {"cwd": cwd, "stdin_path": stdin_path, "timeout_s": timeout_s,
                           "clean_outputs": clean_outputs}
    report: dict[str, Any] = {"available": False, "advice": [], "notes": []}
    try:
        events = _supported_events(perf, caps["user_only"])
        with tempfile.TemporaryDirectory(prefix="cpu_xray_stat_") as tmp:
            # Not stderr: the workload writes there too.
            counts_file = Path(tmp) / "stat.csv"
            started = time.monotonic()
            code, stderr = _run_workload(
                [perf, "stat", "-x,", "-o", str(counts_file), "-e", ",".join(name + suffix for name in events),
                 "--", *argv], **run)
            frequency = _frequency(time.monotonic() - started)
            values = parse_perf_stat(counts_file.read_text(errors="replace")) if code == 0 else {}
        if code != 0:
            report["notes"].append(f"perf stat exited {code}: {stderr.strip()[:200]}")
        elif 0 < values.get("cycles", 0.0) < _MIN_CYCLES:
            report["reason"] = "the workload is too short: process startup would dominate the counters"
            return report
        report["counters"] = summarize_counters(values)
        report["advice"] += counter_advice(report["counters"])
        report["available"] = bool(report["counters"])
        machine = "x86_64" if platform.machine() in ("x86_64", "AMD64") else "arm64"
        with exe.open("rb") as stream:
            metadata = _read_image(stream, machine)
        if machine == "x86_64":
            samples, mappings = _record(perf, "cycles" + suffix, argv, frequency=frequency, **run)
            if len(samples) >= _MIN_SAMPLES:
                weights = _addresses_in(samples, mappings, exe, metadata)
                listing, problem = _disassemble(exe, weights)
                if problem:
                    report["notes"].append(problem)
                if listing is not None:
                    report["code"] = scan_hot_code(listing, weights, sum(s.period for s in samples))
                    report["advice"] += code_advice(report["code"], cpu_has_avx=cpu_has_avx)
                    if report["code"]["executable_share"] < _MIN_EXECUTABLE_SHARE:
                        report["notes"].append(
                            f"only {report['code']['executable_share']:.0%} of sampled cycles were matched to code in "
                            "this executable; the rest may be in libraries, forked workers or assembly without sizes")
                    report["available"] = True
            else:
                report["notes"].append(f"only {len(samples)} samples; the hot code was not inspected")
        precise = _precise_branch_misses(perf, caps["user_only"])
        mispredicting = report["counters"].get("branch_mpki", 0.0) >= _MIN_BRANCH_MPKI
        if mispredicting and not precise:
            report["notes"].append("this host has no precise branch-miss event; mispredicted lines are not listed")
        elif mispredicting:
            samples, mappings = _record(perf, precise, argv, frequency=frequency, **run)
            if len(samples) >= _MIN_SAMPLES:
                counts = _addresses_in(samples, mappings, exe, metadata)
                report["mispredict_sites"] = _mispredict_sites(counts, sum(s.period for s in samples), exe, 6)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        report["notes"].append(f"{type(error).__name__}: {error}"[:300])
    finally:
        for path in clean_outputs or []:
            safe_unlink_regular(path)
    if not report["available"]:
        report["reason"] = "; ".join(report["notes"]) or "no usable samples"
    return report


def render_bottleneck(report: dict[str, Any] | None) -> list[str]:
    if not report:
        return []
    lines = ["", "## Measured Bottleneck (release binary)"]
    if not report.get("available"):
        return lines + [f"- Unavailable: {report.get('reason')}"]
    counters = report.get("counters") or {}
    if "retiring_share" in counters:
        lines.append("- **Issue slots:** " + ", ".join(
            f"{label} {counters[key]:.0%}" for label, key in (
                ("retiring", "retiring_share"), ("bad speculation", "bad_spec_share"),
                ("front end", "fe_bound_share"), ("back end", "be_bound_share"))))
    rest = [f"{label} {counters[key]:.0%} of cycles" for label, key in (
        ("stalled past L2", "l2_miss_stall_share"), ("stalled past L3", "l3_miss_stall_share")) if key in counters]
    if "branch_mpki" in counters:
        rest.append(f"{counters['branch_mpki']:.1f} mispredicts per 1000 instructions")
    if counters.get("clear_mpki", 0.0) >= _MIN_BRANCH_MPKI:
        rest.append(f"{counters['clear_mpki']:.1f} machine clears per 1000 instructions")
    if rest:
        lines.append("- **Counters:** " + ", ".join(rest))
    if report.get("mispredict_sites"):
        lines.append("- **Most mispredicted branches (precise samples):** " + ", ".join(
            f"`{Path(site['source']).name}` in `{site['function']}` {site['share']:.0%}"
            for site in report["mispredict_sites"]))
    lines += [f"- {text}" for text in report.get("advice") or []]
    if len(lines) == 2:
        lines.append("- The available counters do not identify a limiting factor.")
    lines += [f"- **Note:** {text}" for text in report.get("notes") or []]
    return lines
