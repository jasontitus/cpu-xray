"""Linux `perf` sampling backend for hotspot discovery and exact sampled instructions.

This module mirrors the macOS `/usr/bin/sample` + `xctrace` paths:

* `discover_hotspots_perf` records an on-CPU sampling profile of a launched
  command (`perf record`), expands every sampled PC in a DWARF-bearing ELF into
  its full inline chain with `llvm-symbolizer`, and ranks innermost source
  functions by exclusive samples, with inclusive shares over inline ancestors
  and unwound callers.
* `discover_hot_instructions_perf` / `parse_perf_instruction_data` join raw
  sampled PCs to one build-id-verified ELF artifact through the recorded
  `PERF_RECORD_MMAP2` load address, then reuse `resolve_sampled_code`, so
  `analyze --sampled-profile`, `analyze-simd`, `compare-release`,
  `analyze-helpers` and `analyze-dependencies` work on Linux release binaries.

Sampling uses hardware `cycles` when the kernel exposes a PMU and falls back to
the `cpu-clock` software timer otherwise (typical for VMs). Samples identify
where CPU time was spent; they are not causal stall, miss or mispredict counts.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
import functools
import glob
import math
import os
import stat
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Iterable

from .install_hints import install_command
from .hotspot import HotspotEntry, HotspotReport, _compute_amdahl, demangle_symbols, short_symbol_leaf
from .profiler import exec_with_counters, safe_unlink_regular
from .sampled_code import (
    BUILD_ID_MISSING_MESSAGE, NativeCaller, _read_image, _symbolized_frames, read_artifact_identity, resolve_sampled_code,
)
from .sinks import stdout_sink

PERF_DATA_MAGIC = b"PERFILE2"

# Display filtering only: hidden rows remain in the workload denominator.
_SYSTEM_DSO_RE = re.compile(
    r"^(\[kernel\.kallsyms\]|\[vdso\]|\[vsyscall\]|\[unknown\]|(.*/)?(ld-linux[^/]*|libc\.so[^/]*|libm\.so[^/]*|"
    r"libpthread\.so[^/]*|libstdc\+\+\.so[^/]*|libgcc_s\.so[^/]*|libdl\.so[^/]*))$"
)

_HEADER_RE = re.compile(r"^\s*(-?\d+)/(-?\d+)\s+(\d+)\.(\d+):\s+(\d+)\s+(\S+?):(?:\s+(.*))?$")
_FRAME_RE = re.compile(r"^\s*([0-9a-fA-F]+)\s+(.*)$")
_MMAP_RE = re.compile(
    r"PERF_RECORD_MMAP2?\s+(-?\d+)/(-?\d+):\s+\[0x([0-9a-fA-F]+)\(0x([0-9a-fA-F]+)\)\s+@\s+(0x[0-9a-fA-F]+|\d+)"
    r"(?:\s[^\]]*)?\]:\s+(\S+)\s+(.*?)\s*$"
)
_TIME_PREFIX_RE = re.compile(r"^\s*-?\d+/-?\d+\s+(\d+)\.(\d+):")


@dataclass(frozen=True)
class PerfFrame:
    ip: int
    symbol: str
    dso: str


@dataclass
class PerfSample:
    pid: int
    tid: int
    time_ns: int
    period: int
    event: str
    frames: list[PerfFrame] = field(default_factory=list)


@dataclass(frozen=True)
class PerfMapping:
    pid: int
    start: int
    length: int
    pgoff: int
    path: str
    executable: bool
    time_ns: int


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------

def _version_key(path: str) -> tuple:
    return tuple(int(part) if part.isdigit() else -1 for part in re.split(r"[.\-]", Path(path).parent.name))


@functools.lru_cache(maxsize=1)
def find_perf() -> str | None:
    """Locate a working `perf` binary.

    Distribution wrappers (e.g. Ubuntu's `/usr/bin/perf`) refuse to run when the
    exact kernel's tools package is absent; a versioned linux-tools binary from
    another kernel still records and reports correctly, so those are tried too.
    `CPU_XRAY_PERF` overrides discovery.
    """
    candidates: list[str] = []
    override = os.environ.get("CPU_XRAY_PERF")
    if override:
        candidates.append(override)
    which = shutil.which("perf")
    if which:
        candidates.append(which)
    versioned = glob.glob("/usr/lib/linux-tools/*/perf") + glob.glob("/usr/lib/linux-tools-*/perf")
    candidates.extend(sorted(versioned, key=_version_key, reverse=True))
    for candidate in dict.fromkeys(candidates):
        try:
            result = subprocess.run([candidate, "version"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and "perf version" in result.stdout:
            return candidate
    return None


def _paranoid_level() -> int | None:
    try:
        return int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip())
    except (OSError, ValueError):
        return None


@functools.lru_cache(maxsize=4)
def perf_capabilities(perf: str) -> dict[str, Any]:
    """Probe which sampling event works: hardware cycles, else the cpu-clock timer."""
    paranoid = _paranoid_level()
    user_only = os.geteuid() != 0 and (paranoid is None or paranoid >= 2)
    suffix = ":u" if user_only else ""
    hardware = False
    detail = ""
    try:
        result = subprocess.run([perf, "stat", "-x,", "-e", f"cycles{suffix}", "--", "true"],
                                capture_output=True, text=True, timeout=20)
        first = next((line for line in result.stderr.splitlines() if line and not line.startswith("#")), "")
        value = first.split(",", 1)[0].strip()
        hardware = result.returncode == 0 and value.isdigit() and int(value) > 0
        detail = first
    except (OSError, subprocess.SubprocessError) as error:
        detail = str(error)
    try:
        usage = subprocess.run([perf, "record", "-h"], capture_output=True, text=True, timeout=20)
        user_callchains = "--user-callchains" in usage.stdout + usage.stderr
    except (OSError, subprocess.SubprocessError):
        user_callchains = False
    return {
        "perf": perf,
        "user_callchains": user_callchains,
        "hardware_cycles": hardware,
        "event": f"cycles{suffix}" if hardware else f"cpu-clock{suffix}",
        "user_only": user_only,
        "perf_event_paranoid": paranoid,
        "probe": detail,
    }


def is_perf_data(path: str | Path) -> bool:
    try:
        with Path(path).open("rb") as stream:
            return stream.read(8) == PERF_DATA_MAGIC
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Recording and parsing
# ---------------------------------------------------------------------------

def _open_regular_stdin(path: str | Path):
    """Open a workload input like `cpu_runner --stdin`: regular file, no final symlink."""
    fd = os.open(str(Path(path).absolute()), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK)
    handle = os.fdopen(fd, "rb")
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        handle.close()
        raise OSError(f"stdin is not a regular file: {path}")
    os.set_blocking(fd, True)
    return handle


def record_command(
    argv: list[str],
    output: Path,
    *,
    cwd: str | Path | None = None,
    sample_seconds: float = 1.0,
    warmup_seconds: float = 0.0,
    frequency: int = 1999,
    call_graph: str = "dwarf",
    env: dict[str, str] | None = None,
    clean_outputs: list[Path] | None = None,
    stdin_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Launch `argv` under `perf record`; stop recording after warmup + seconds.

    `--delay` excludes the warmup from sampling. When the window ends while the
    workload is still running, perf is interrupted (it then terminates the
    workload), so time-limited captures do not prove successful completion.
    """
    warnings: list[str] = []
    perf = find_perf()
    if perf is None:
        raise RuntimeError(f"Linux `perf` not found ({install_command('perf')}); or set CPU_XRAY_PERF")
    caps = perf_capabilities(perf)
    command = [perf, "record", "-q", "-e", caps["event"], "-F", str(frequency), "-o", str(output)]
    if call_graph in ("dwarf", "auto"):
        command += ["--call-graph", "dwarf,16384"]
    elif call_graph == "fp":
        command += ["-g"]
    elif call_graph != "none":
        raise ValueError("call_graph must be auto, dwarf, fp or none")
    if call_graph != "none" and caps["user_only"] and caps.get("user_callchains"):
        # Recent kernels refuse unprivileged call chains unless kernel frames are
        # explicitly excluded from them, even when the event is already `:u`.
        # Older perf rejects the option, and does not need it.
        command += ["--user-callchains"]
    if warmup_seconds > 0:
        command += ["--delay", str(max(1, int(round(warmup_seconds * 1000))))]
    command += ["--", *argv]
    window = warmup_seconds + sample_seconds
    if clean_outputs:
        for out_p in clean_outputs:
            safe_unlink_regular(out_p)
    started = time.monotonic()
    stdin_handle = _open_regular_stdin(stdin_path) if stdin_path is not None else None
    try:
        with stdout_sink() as sink:
            proc = subprocess.Popen(command, cwd=str(cwd) if cwd is not None else None,
                                    stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL,
                                    stdout=sink, stderr=subprocess.PIPE, text=True,
                                    start_new_session=True, env={**os.environ, **env} if env else None)
    finally:
        if stdin_handle is not None:
            stdin_handle.close()
    interrupted = False
    try:
        try:
            _, stderr = proc.communicate(timeout=window + 0.25)
        except subprocess.TimeoutExpired:
            interrupted = True
            proc.send_signal(signal.SIGINT)
            try:
                _, stderr = proc.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                _, stderr = proc.communicate()
                warnings.append("PERF_RECORD_KILLED: perf did not finish writing after SIGINT.")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elapsed = time.monotonic() - started
    if interrupted:
        warnings.append("CAPTURE_TIME_LIMIT: perf stopped the launched workload at the sampling limit; "
                        "completion of the workload is not established by this capture.")
    elif proc.returncode not in (0, None):
        warnings.append(f"PERF_RECORD_EXIT: perf exited with code {proc.returncode}: {stderr.strip()[:300]}")
    if not interrupted and elapsed < window:
        warnings.append("SHORT_WORKLOAD: the target exited before warmup plus the sampling interval elapsed.")
    if not caps["hardware_cycles"]:
        warnings.append("SAMPLING_EVENT_CPU_CLOCK: no hardware PMU exposed; samples use the cpu-clock "
                        "software timer (on-CPU time), not cycles.")
    return caps, warnings


def run_perf_script(data: Path, *, timeout_s: float = 600.0) -> str:
    perf = find_perf()
    if perf is None:
        raise RuntimeError(f"Linux `perf` not found ({install_command('perf')}); or set CPU_XRAY_PERF")
    result = subprocess.run(
        [perf, "script", "-i", str(data), "-F", "pid,tid,time,period,event,ip,sym,dso",
         "--show-mmap-events", "--no-inline"],
        capture_output=True, text=True, timeout=timeout_s,
    )
    if result.returncode != 0:
        raise RuntimeError(f"perf script failed: {result.stderr.strip()[:500]}")
    return result.stdout


def _capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def recorded_build_ids(data: Path) -> dict[str, str] | None:
    """Build-ids perf recorded at capture time, keyed by DSO path (None if unreadable)."""
    perf = find_perf()
    if perf is None:
        return None
    try:
        result = subprocess.run([perf, "buildid-list", "-i", str(data)], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    ids: dict[str, str] = {}
    for line in result.stdout.splitlines():
        build_id, _, path = line.strip().partition(" ")
        if build_id and path and re.fullmatch(r"[0-9a-fA-F]{8,128}", build_id):
            ids[path.strip()] = build_id.upper()
    return ids


def same_build_id(recorded: str | None, on_disk: str | None) -> bool:
    """Compare build-ids written differently: perf prints raw hex, cpu-xray
    formats 16-byte ids as UUIDs, and older perf zero-pads short ids (Zig and
    lld `--build-id=fast`) to 20 bytes."""
    if not recorded or not on_disk:
        return False
    a = recorded.replace("-", "").upper()
    b = on_disk.replace("-", "").upper()
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    return longer.startswith(shorter) and not longer[len(shorter):].strip("0")


def recorded_call_graph(data: Path) -> str:
    """Return the capture's unwinding mode (`dwarf`, `fp` or `none`) from its header cmdline."""
    perf = find_perf()
    if perf is None:
        return "none"
    try:
        result = subprocess.run([perf, "report", "--header-only", "-i", str(data)],
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "none"
    cmdline = next((line for line in result.stdout.splitlines() if "cmdline" in line), "")
    cmdline = cmdline.split(" -- ", 1)[0]  # perf's options only, never the workload argv
    if re.search(r"(^|\s)(--call-graph[= ]dwarf|-g\s+dwarf)", cmdline) or "--call-graph=dwarf" in cmdline:
        return "dwarf"
    if re.search(r"(^|\s)(-g|--call-graph)(\s|=|$)", cmdline):
        return "fp"
    return "none"


def _parse_frame(text: str) -> PerfFrame | None:
    match = _FRAME_RE.match(text)
    if not match:
        return None
    rest = match.group(2).rstrip()
    symbol, dso = rest, ""
    if rest.endswith(")"):
        head, sep, tail = rest.rpartition(" (")
        if sep:
            symbol, dso = head, tail[:-1]
        elif rest.startswith("("):
            symbol, dso = "", rest[1:-1]
    return PerfFrame(int(match.group(1), 16), symbol.strip(), dso.strip())


def parse_perf_script(text: str) -> tuple[list[PerfSample], list[PerfMapping]]:
    """Parse `perf script -F pid,tid,time,period,event,ip,sym,dso --show-mmap-events`."""
    samples: list[PerfSample] = []
    mappings: list[PerfMapping] = []
    current: PerfSample | None = None
    for line in text.splitlines():
        if not line.strip():
            current = None
            continue
        if "PERF_RECORD_MMAP" in line:
            current = None
            match = _MMAP_RE.search(line)
            if match:
                prefix = _TIME_PREFIX_RE.match(line)
                stamp = int(prefix.group(1)) * 1_000_000_000 + int(prefix.group(2).ljust(9, "0")[:9]) if prefix else 0
                prot = match.group(6)
                mappings.append(PerfMapping(
                    pid=int(match.group(1)), start=int(match.group(3), 16), length=int(match.group(4), 16),
                    pgoff=int(match.group(5), 0), path=match.group(7), executable="x" in prot, time_ns=stamp,
                ))
            continue
        if "PERF_RECORD_" in line:
            current = None
            continue
        header = _HEADER_RE.match(line)
        if header and not line.startswith("\t"):
            seconds, fraction = header.group(3), header.group(4)
            current = PerfSample(
                pid=int(header.group(1)), tid=int(header.group(2)),
                time_ns=int(seconds) * 1_000_000_000 + int(fraction.ljust(9, "0")[:9]),
                period=int(header.group(5)), event=header.group(6),
            )
            samples.append(current)
            rest = (header.group(7) or "").strip()
            if rest:
                _append_frame(current, _parse_frame(rest))
            continue
        if current is not None:
            _append_frame(current, _parse_frame(line))
    return samples, mappings


def _append_frame(sample: PerfSample, frame: PerfFrame | None) -> None:
    """Keep physical frames only. Captures are scripted with `--no-inline`, but
    older or foreign `perf script` output can expand inline frames as `(inlined)`
    rows that repeat the previous physical PC; drop only such repeats. A lone
    `(inlined)` row (perf's label when the DWARF name differs from the ELF symbol,
    e.g. `.constprop` clones) is the physical frame and is kept."""
    if frame is None:
        return
    if frame.dso == "inlined":
        if sample.frames and sample.frames[-1].ip == frame.ip:
            return
        frame = PerfFrame(frame.ip, frame.symbol, "")
    sample.frames.append(frame)


def _same_file(a: str, b: str | Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(str(b))


def _mapping_for(mappings: Iterable[PerfMapping], pid: int, ip: int, path: str | None = None,
                 time_ns: int | None = None) -> PerfMapping | None:
    """Latest executable mapping covering `ip` that existed at `time_ns` (exec,
    dlclose/dlopen can reuse an address; earlier samples keep the earlier image)."""
    best = None
    for mapping in mappings:
        if mapping.pid not in (pid, -1) or not mapping.executable:
            continue
        if not mapping.start <= ip < mapping.start + mapping.length:
            continue
        if path is not None and mapping.path != path:
            continue
        if time_ns is not None and mapping.time_ns > time_ns:
            continue
        if best is None or mapping.time_ns >= best.time_ns:
            best = mapping
    return best


class _MappingIndex:
    """Per-(pid, ip) candidate cache so time-aware lookups stay cheap."""

    def __init__(self, mappings: list[PerfMapping]):
        self._by_pid: dict[int, list[PerfMapping]] = collections.defaultdict(list)
        for mapping in mappings:
            if mapping.executable:
                self._by_pid[mapping.pid].append(mapping)
        self._cache: dict[tuple[int, int], list[PerfMapping]] = {}

    def find(self, pid: int, ip: int, time_ns: int) -> PerfMapping | None:
        key = (pid, ip)
        candidates = self._cache.get(key)
        if candidates is None:
            candidates = sorted((m for m in (*self._by_pid.get(pid, ()), *self._by_pid.get(-1, ()))
                                 if m.start <= ip < m.start + m.length), key=lambda m: m.time_ns)
            self._cache[key] = candidates
        best = None
        for mapping in candidates:
            if mapping.time_ns <= time_ns:
                best = mapping
        return best


def _is_file_backed(path: str) -> bool:
    """A mapping backed by a regular file (not //anon, [heap], memfd or a JIT perf map)."""
    return (path.startswith("/") and not path.startswith("//") and not path.startswith("/memfd:")
            and not path.endswith(" (deleted)") and not re.fullmatch(r"/tmp/perf-\d+\.map", path)
            and os.path.isfile(path))


def _object_address(mapping: PerfMapping, metadata, ip: int) -> int | None:
    """Convert a runtime PC to the image's link-time virtual address via PT_LOAD."""
    file_offset = ip - mapping.start + mapping.pgoff
    for start, end, offset in metadata.segments:
        if offset <= file_offset < offset + (end - start):
            return file_offset - offset + start
    return None


def _load_slide(mapping: PerfMapping, metadata) -> int | None:
    """Slide of the PT_LOAD segment this mapping was created for.

    The kernel maps a segment from its page-aligned file offset, so the segment
    has `pgoff <= p_offset < pgoff + page`. Linkers such as lld place the R+X
    segment at an unaligned offset inside a page shared with a read-only
    segment, so several segments can qualify; an executable mapping belongs to
    the one containing executable sections. slide = start + (p_offset - pgoff) - p_vaddr.
    """
    page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    candidates = [(start, end, offset) for start, end, offset in metadata.segments
                  if mapping.pgoff <= offset < mapping.pgoff + page and offset < mapping.pgoff + mapping.length]
    if mapping.executable and len(candidates) > 1:
        executable = [segment for segment in candidates
                      if any(low < segment[1] and segment[0] < high for low, high in metadata.executable_ranges)]
        candidates = executable or candidates
    slides = {mapping.start + (offset - mapping.pgoff) - start for start, _, offset in candidates}
    return slides.pop() if len(slides) == 1 else None


# ---------------------------------------------------------------------------
# DWARF inline expansion
# ---------------------------------------------------------------------------

# Source trees of toolchain-shipped libraries whose inlined helpers fold into
# the project frame that inlined them: Rust core/alloc/std (remapped to
# /rustc/<commit>/library or a rustup src component), libstdc++/libc++ headers,
# and Zig's lib/std.
_LIBRARY_SOURCE_RE = re.compile(
    r"(^/rustc/[0-9a-f]{7,}/library/|/lib/rustlib/src/rust/library/|/include/c\+\+/|/c\+\+/v1/|"
    r"/lib/zig/std/|/\.?zig[^/]*/lib/std/)"
)


# CPython's bytecode loop: time "in" it is the Python function's own bytecode.
_INTERPRETER_LOOP = {"_PyEval_EvalFrameDefault": "(bytecode)", "_PyEval_EvalFrame": "(bytecode)"}


_INTERPRETER_DSO_RE = re.compile(r"(?:lib)?python\d*(?:\.\d+)*[a-z]*(?:\.so[.\d]*)?|perf-\d+\.map")


def _is_extension_dso(name: str) -> bool:
    """A file-backed native module that is neither the interpreter nor a
    system library (`_speedups.cpython-312-x86_64-linux-gnu.so`, a PyO3
    module); its code is user code even when Python drives it."""
    if not name or name in {"?", "[unknown]"} or name.startswith("["):
        return False
    return not _INTERPRETER_DSO_RE.fullmatch(name) and not _SYSTEM_DSO_RE.match(name)


def _python_function(name: str) -> str:
    """`py::Class.method:/path/file.py` -> `Class.method` (perf-map frame)."""
    body = name[4:]
    function, sep, _ = body.rpartition(":")
    return function if sep else body


def _python_file(name: str) -> str | None:
    body = name[4:]
    _, sep, path = body.rpartition(":")
    return Path(path).name if sep and path else None


def _is_library_source(path: str | None) -> bool:
    return bool(path) and bool(_LIBRARY_SOURCE_RE.search(path))


def _inline_project_index(chain) -> int:
    """First proven project frame after an inline toolchain-library prefix."""
    skip = 0
    while skip < len(chain) - 1 and _is_library_source(chain[skip].file):
        skip += 1
    if skip and chain[skip].file and chain[skip].file != "??" and chain[skip].line > 0:
        if not _is_library_source(chain[skip].file):
            return skip
    return 0


def _symbolize(path: str, addresses: set[int]) -> dict[int, list]:
    """Return llvm-symbolizer inline chains (innermost first) per object address."""
    from .ir_asm_analyzer import _find_llvm_tool

    symbolizer = _find_llvm_tool("llvm-symbolizer")
    if not symbolizer or not addresses:
        return {}
    chains: dict[int, list] = {}
    ordered = sorted(addresses)
    for start in range(0, len(ordered), 2048):
        batch = set(ordered[start:start + 2048])
        try:
            result = subprocess.run(
                [symbolizer, f"--obj={path}", "--output-style=JSON", "--inlines", "--demangle"],
                input="".join(f"{hex(address)}\n" for address in sorted(batch)),
                capture_output=True, text=True, timeout=120,
            )
            records = _symbolized_frames(result.stdout, batch)
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        for address, (frames, _) in records.items():
            if frames and any(frame.function and frame.function != "??" for frame in frames):
                chains[address] = frames
    return chains


# ---------------------------------------------------------------------------
# Function-level hotspots
# ---------------------------------------------------------------------------

def _window(samples: list[PerfSample], warmup_seconds: float, sample_seconds: float | None,
            *, already_delayed: bool) -> list[PerfSample]:
    if not samples:
        return []
    start = min(sample.time_ns for sample in samples)
    if not already_delayed:
        start += int(warmup_seconds * 1e9)
    end = start + int(sample_seconds * 1e9) if sample_seconds is not None else None
    return [sample for sample in samples if sample.time_ns >= start and (end is None or sample.time_ns < end)]


# Above this share of the sampled CPU time in one thread, the others cannot move a function's
# share of the run by more than a few percent, so single-thread speedup estimates still hold.
_ONE_THREAD_SHARE = 0.95


def hotspots_from_samples(
    samples: list[PerfSample],
    mappings: list[PerfMapping],
    *,
    top_k: int = 12,
    include_system: bool = False,
    recorded_ids: dict[str, str] | None = None,
    attribute_library: bool = False,
) -> tuple[list[HotspotEntry], float, list[str]]:
    """Rank innermost (inline-expanded) source functions by exclusive on-CPU time.

    Samples are weighted by their recorded period: with frequency sampling
    (`-F`) a new thread's first samples carry small periods, so equal counting
    would over-weight short-lived threads.

    With `attribute_library`, a sample whose innermost frames are in libc, the
    loader or the kernel (`memcmp`, `read`, page faults) is charged to the
    innermost non-system frame that called them, and the library function it
    called is kept as that row's detail: the optimizable code is the caller.
    """
    warnings: list[str] = []
    weight_of = {id(sample): float(sample.period) if sample.period > 0 else 1.0 for sample in samples}
    total = float(sum(weight_of.values()))
    index = _MappingIndex(mappings)
    # Expand every frame that lives in a file-backed ELF with DWARF. Cache keys
    # include the mapping (time-dependent) and whether the frame is a return
    # address: the same IP can be a leaf in one sample and a caller in another.
    per_image: dict[str, set[int]] = collections.defaultdict(set)
    resolved_frames: dict[tuple, tuple[str, int, bool] | None] = {}
    frame_keys: dict[tuple[int, int], tuple] = {}
    metadata_cache: dict[str, Any] = {}

    def metadata_for(path: str):
        if path not in metadata_cache:
            metadata = None
            try:
                with open(path, "rb") as stream:
                    if stream.read(4) == b"\x7fELF":
                        # Function-level attribution does not claim artifact
                        # identity, so an image without a build-id (Zig's
                        # default) is read, with a warning.
                        metadata = _read_image(stream, "x86_64" if os.uname().machine == "x86_64" else "arm64",
                                               require_build_id=False)
            except (OSError, ValueError) as error:
                warnings.append(f"IMAGE_UNREADABLE({Path(path).name}): {error}; its frames keep perf symbols "
                                "without source lines.")
            if metadata is not None:
                recorded = (recorded_ids or {}).get(path)
                if not metadata.image_uuid:
                    warnings.append(
                        f"BUILD_ID_MISSING({Path(path).name}): source lines assume the file on disk is the binary "
                        "that ran; rebuilding it after the capture silently misattributes samples. "
                        f"{_capitalized(BUILD_ID_MISSING_MESSAGE.split('; ', 1)[1])}.")
                elif recorded and not same_build_id(recorded, metadata.image_uuid):
                    warnings.append(f"ARTIFACT_IDENTITY_MISMATCH({Path(path).name}): perf recorded build-id "
                                    f"{recorded} but the file on disk is {metadata.image_uuid}; its frames keep perf "
                                    "symbols without DWARF source lines.")
                    metadata = None
            metadata_cache[path] = metadata
        return metadata_cache[path]

    for sample in samples:
        for depth, frame in enumerate(sample.frames):
            mapping = index.find(sample.pid, frame.ip, sample.time_ns)
            key = (sample.pid, frame.ip, depth > 0, mapping)
            frame_keys[(id(sample), depth)] = key
            if key in resolved_frames:
                continue
            resolved_frames[key] = None
            if mapping is None or not _is_file_backed(mapping.path):
                continue
            metadata = metadata_for(mapping.path)
            if metadata is None:
                continue
            address = _object_address(mapping, metadata, frame.ip)
            if address is None:
                continue
            resolved_frames[key] = (mapping.path, address, depth > 0)
            # Return addresses point after the call: symbolize the call itself.
            per_image[mapping.path].add(address)
            if depth > 0 and address > 0:
                per_image[mapping.path].add(address - 1)
    chains = {path: _symbolize(path, addresses) for path, addresses in per_image.items()}
    if per_image and not any(chains.values()):
        warnings.append("DWARF_UNAVAILABLE: llvm-symbolizer returned no inline chains; build with -g for "
                        "inline-function attribution (falling back to perf symbols).")

    exclusive: collections.Counter = collections.Counter()
    inclusive: collections.Counter = collections.Counter()
    callers: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    locations: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    source_paths: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    offsets: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    compiled: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    compiled_total: collections.Counter = collections.Counter()
    helpers: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    binaries: dict[str, str] = {}
    threads: collections.Counter = collections.Counter()
    python_weight = 0.0
    attributed_weight = 0.0
    for sample in samples:
        threads[(sample.pid, sample.tid)] += weight_of[id(sample)]
        stack: list[tuple[str, str, str | None, str | None]] = []  # (function, dso, location, offset)
        files: dict[int, str] = {}  # stack index -> full source path
        expanded: set[int] = set()  # stack indexes that came from an inline chain
        library_leaf = None
        for depth, frame in enumerate(sample.frames):
            info = resolved_frames.get(frame_keys[(id(sample), depth)])
            chain = None
            if info is not None:
                path, address, is_return = info
                lookup = address - 1 if is_return and address > 0 else address
                chain = chains.get(path, {}).get(lookup) or chains.get(path, {}).get(address)
            if chain:
                # Inlined toolchain-library helpers (`<u64>::swap_bytes`,
                # `std::vector::operator[]`, `mem.readInt`) are not actionable
                # on their own: charge them to the innermost project frame
                # that inlined them, at that frame's call-site line, and keep
                # the helper as a detail. Only inline frames fold; a physical
                # (non-inlined) library function stays its own row.
                skip = _inline_project_index(chain) if not stack else 0
                if skip:
                    via = chain[0].function
                for inline_index, item in enumerate(chain[skip:], skip):
                    location = f"{Path(item.file).name}:{item.line}" if item.file and item.line > 0 else None
                    if location:
                        files[len(stack)] = item.file
                    expanded.add(len(stack))
                    stack.append((item.function, Path(info[0]).name, location,
                                  f"+{hex(info[1])}" if inline_index == len(chain) - 1 else None))
                if skip:
                    library_leaf = via
            else:
                name = frame.symbol if frame.symbol and frame.symbol != "[unknown]" else f"[{Path(frame.dso).name or 'unknown'}]"
                stack.append((name, Path(frame.dso).name if frame.dso else "?", None, None))
        if not stack:
            continue
        weight = weight_of[id(sample)]
        python_frames = [index for index, item in enumerate(stack) if item[0].startswith("py::")]
        extension = next((index for index in range(python_frames[0]) if _is_extension_dso(stack[index][1])),
                         None) if python_frames else None
        if extension is not None:
            # Native extension code (a C/Rust/Cython module) called from
            # Python: it is the hot code, so it keeps its own row; the caller
            # is the next extension frame, else the calling Python function.
            first = extension
            leaf, leaf_bin, leaf_loc, _ = stack[extension]
            if extension > 0 and library_leaf is None:
                library_leaf = stack[0][0]
            following = extension + 1
            caller = (stack[following][0] if following < python_frames[0] and _is_extension_dso(stack[following][1])
                      else stack[python_frames[0]][0])
        elif python_frames:
            # Interpreted code: charge the innermost Python function (perf map
            # frame) and keep the native code it was running as detail; the
            # caller is the next Python frame, not the interpreter loop.
            python_weight += weight
            first = python_frames[0]
            leaf, leaf_bin, _, _ = stack[first]
            leaf_loc = _python_file(leaf)
            library_leaf = (_INTERPRETER_LOOP.get(stack[0][0], stack[0][0]) if first > 0 else None)
            caller = stack[python_frames[1]][0] if len(python_frames) > 1 else "(root)"
        else:
            first = 0
            if attribute_library and _is_system_frame(stack[0]):
                project = next((index for index, item in enumerate(stack) if not _is_system_frame(item)), None)
                if project is not None:
                    first = project
                    called = stack[project - 1][0]
                    library_leaf = "(PLT call stub)" if called == "_init" else called
                    attributed_weight += weight
            leaf, leaf_bin, leaf_loc, _ = stack[first]
            caller = stack[first + 1][0] if len(stack) > first + 1 else "(root)"
        exclusive[leaf] += weight
        binaries.setdefault(leaf, leaf_bin)
        if leaf_loc:
            locations[leaf][leaf_loc] += weight
            if first in files:
                source_paths[(leaf, leaf_loc)][files[first]] += weight
        # Inline frames precede the compiled function that holds them, which alone carries an offset.
        holder = next((item for item in stack[first:] if item[3]), None) if first in expanded else None
        owner = holder[0] if holder else leaf
        compiled[leaf][owner] += weight
        compiled_total[owner] += weight
        if library_leaf:
            helpers[leaf][library_leaf] += weight
        for function, _, _, offset in stack:
            if offset:
                offsets[function][offset] += weight
                break
        callers[leaf][caller] += weight
        for function in {item[0] for item in stack}:
            inclusive[function] += weight
            binaries.setdefault(function, next(item[1] for item in stack if item[0] == function))
    busiest = max(threads.values()) / total if total else 0.0
    ambiguous = len(threads) > 1 and busiest < _ONE_THREAD_SHARE
    if ambiguous:
        warnings.append("AMDAHL_UNAVAILABLE: samples span multiple threads/processes; CPU-sample shares are "
                        "not wall-clock leverage.")
    elif len(threads) > 1:
        warnings.append(f"AMDAHL_ESTIMATE: one of {len(threads)} threads holds {100 * busiest:.1f}% of the samples, "
                        "so speedups are estimated as for a single thread.")

    def is_system(function: str) -> bool:
        return bool(_SYSTEM_DSO_RE.match(binaries.get(function, ""))) or binaries.get(function, "").startswith("[")

    demangled = demangle_symbols([name for name in set(exclusive) | set(inclusive) | set(compiled_total)
                                  if not name.startswith("py::")])
    demangled.update({name: _python_function(name) for name in set(exclusive) | set(inclusive) | set(
        caller for counter in callers.values() for caller in counter) if name.startswith("py::")})
    if attributed_weight and total:
        warnings.append(f"LIBRARY_TIME_ATTRIBUTED: {100 * attributed_weight / total:.1f}% of samples were in "
                        "libc/loader/kernel code; each is charged to the project function that called it "
                        "(the library function is listed per row).")
    if python_weight and total:
        warnings.append(f"PYTHON_ATTRIBUTION: {100 * python_weight / total:.1f}% of samples were inside Python "
                        "functions; their exclusive share includes the native code they called (listed per row).")
    ranked = [name for name, _ in exclusive.most_common() if include_system or not is_system(name)][:top_k]
    entries = []
    for rank, name in enumerate(ranked, 1):
        weight = exclusive[name]
        share = weight / total if total else 0.0
        s15, s20, smax = (None, None, None) if ambiguous else _compute_amdahl(share)
        caller = callers[name].most_common(1)[0][0] if callers[name] else "(root)"
        nice = demangled.get(name, name)
        location = locations[name].most_common(1)[0][0] if locations[name] else None
        owner = compiled[name].most_common(1)[0][0]
        entries.append(HotspotEntry(
            rank=rank, symbol=name, demangled=nice, bare_name=short_symbol_leaf(nice),
            binary=binaries.get(name, "?"),
            exclusive_pct=round(100 * share, 2),
            inclusive_pct=round(min(100.0, 100 * inclusive[name] / total), 2) if total else 0.0,
            exclusive_weight=float(weight), inclusive_weight=float(max(weight, inclusive[name])),
            top_caller=demangled.get(caller, caller),
            source_location=location,
            source_path=(source_paths[(name, location)].most_common(1)[0][0]
                         if location and source_paths.get((name, location)) else None),
            compiled_function=demangled.get(owner, owner),
            compiled_function_pct=round(100 * compiled_total[owner] / total, 2) if total else None,
            hot_offsets=[offset for offset, _ in offsets[name].most_common(4)],
            inlined_library_helpers=[
                {"function": demangled.get(helper, helper), "exclusive_pct": round(100 * value / total, 2)}
                for helper, value in helpers[name].most_common(3)
            ] if total else [],
            amdahl_speedup_if_1_5x=s15, amdahl_speedup_if_2_0x=s20, amdahl_max_ceiling=smax,
        ))
    hidden = sum(weight for name, weight in exclusive.items() if not include_system and is_system(name))
    if hidden and total:
        warnings.append(f"SYSTEM_FRAMES_HIDDEN: {100 * hidden / total:.1f}% of samples are in kernel/libc/loader "
                        "frames (kept in the denominator; use --include-system to list them).")
    return entries, total, warnings


def _is_system_frame(item: tuple[str, str, str | None, str | None]) -> bool:
    """A frame in libc, the loader or the kernel, or a PLT stub on the way there."""
    name, dso = item[0], item[1] or ""
    return (bool(_SYSTEM_DSO_RE.match(dso)) or dso.startswith("[") or name.endswith("@plt")
            or name in ("_init", "[unknown]"))


_PYTHON_RE = re.compile(r"python(?:\d+(?:\.\d+)*)?t?(?:-dbg)?$")


def python_perf_support(argv: list[str], cwd: str | Path | None = None) -> dict[str, Any] | None:
    """CPython target detection for perf-map (`-X perf`) profiling.

    Returns None for non-Python targets, else {"version", "perf_maps"}. The
    perf trampoline exists from CPython 3.12 on Linux when built with it.
    """
    if not argv or not _PYTHON_RE.fullmatch(Path(argv[0]).name):
        return None
    try:
        result = subprocess.run(
            [argv[0], "-c", "import sys, sysconfig; print(sys.implementation.name, *sys.version_info[:2], "
                            "sysconfig.get_config_var('PY_HAVE_PERF_TRAMPOLINE') or 0)"],
            cwd=str(cwd) if cwd is not None else None, capture_output=True, text=True, timeout=20)
        name, major, minor, trampoline = result.stdout.split()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    supported = name == "cpython" and (int(major), int(minor)) >= (3, 12) and trampoline not in ("0", "None")
    return {"version": f"{major}.{minor}", "implementation": name, "perf_maps": supported}


def _remove_perf_maps(samples: list[PerfSample], started: float,
                      mappings: Iterable[PerfMapping] = ()) -> None:
    """Delete /tmp/perf-<pid>.map files the profiled interpreter left behind:
    every process the capture saw (sampled or only mapped, such as a short
    child), written since the capture started."""
    for pid in {sample.pid for sample in samples} | {mapping.pid for mapping in mappings}:
        path = Path(f"/tmp/perf-{pid}.map")
        try:
            if path.is_file() and path.stat().st_mtime >= started - 1:
                path.unlink()
        except OSError:
            pass


def discover_hotspots_perf(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    sample_seconds: float = 1.0,
    top_k: int = 12,
    include_system: bool = False,
    warmup_seconds: float = 0.0,
    call_graph: str = "auto",
    trace_output: str | Path | None = None,
    env: dict[str, str] | None = None,
    clean_outputs: list[Path] | None = None,
    timeout_s: float | None = None,
    stdin_path: str | Path | None = None,
    attribute_library: bool = False,
) -> HotspotReport:
    """Linux equivalent of `/usr/bin/sample` discovery, using `perf record`.

    A CPython >= 3.12 target is profiled with perf maps (`PYTHONPERFSUPPORT=1`,
    the `-X perf` trampoline) so samples resolve to Python functions; `auto`
    unwinding then uses frame pointers, which walk through the trampolines
    where DWARF unwinding stops.
    """
    if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    warnings = ["COUNTER_SCOPE: counters cover a separate whole-process run, not the sampled interval."]
    probe_timeout = timeout_s if timeout_s is not None else max(30.0, warmup_seconds + sample_seconds * 10.0)
    counters = exec_with_counters(argv, label="profile_probe", cwd=cwd,
                                  timeout_s=probe_timeout, env=env, clean_outputs=clean_outputs,
                                  stdin_path=stdin_path)
    if counters.exit_code != 0:
        return HotspotReport(mode="perf", total_weight=0.0, weight_unit="samples", exec_counters=counters,
                             warnings=[f"Target command exited with code {counters.exit_code}"])
    if find_perf() is None:
        warnings.append(f"Linux `perf` not found ({install_command('perf')}); or set CPU_XRAY_PERF. "
                        "Returning whole-process counters only.")
        return HotspotReport(mode="counters_only", total_weight=0.0, weight_unit="samples",
                             exec_counters=counters, warnings=warnings)
    if trace_output is not None and Path(trace_output).exists():
        raise ValueError("trace_output already exists; refusing to overwrite it")
    resolved = _resolve_argv(argv, cwd)
    python = python_perf_support(resolved, cwd)
    perf_env: dict[str, str] | None = dict(env) if env else None
    if python is not None and python["perf_maps"]:
        perf_env = {**(perf_env or {}), "PYTHONPERFSUPPORT": "1"}
        if call_graph == "auto":
            call_graph = "fp"
        elif call_graph == "dwarf":
            warnings.append("PYTHON_DWARF_UNWIND: DWARF unwinding stops at CPython's perf trampolines, so Python "
                            "callers and inclusive shares are incomplete; omit --call-graph to use frame pointers.")
        warnings.append(f"PYTHON_PERF_MAPS: CPython {python['version']} ran with perf maps (-X perf); samples are "
                        "attributed to the innermost Python function, with the native code it was running listed "
                        "as detail. Perf maps resolve functions, not lines.")
    elif python is not None:
        warnings.append(f"PYTHON_PERF_MAPS_UNAVAILABLE: {python['implementation']} {python['version']} has no perf "
                        "trampoline (CPython >= 3.12 on Linux); samples show interpreter C functions, not Python "
                        "functions.")
    if call_graph == "auto":
        call_graph = "dwarf"
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="cpu-xray-perf-") as temporary:
        data = Path(trace_output).resolve() if trace_output is not None else Path(temporary) / "perf.data"
        caps, record_warnings = record_command(
            resolved, data, cwd=cwd, sample_seconds=sample_seconds,
            warmup_seconds=warmup_seconds, call_graph=call_graph, env=perf_env,
            clean_outputs=clean_outputs, stdin_path=stdin_path)
        warnings.extend(record_warnings)
        script = None
        if data.exists():
            try:
                script = run_perf_script(data)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                warnings.append(f"PERF_RECORD_FAILED: the capture is unreadable ({error}).")
        else:
            warnings.append("PERF_RECORD_FAILED: no perf.data was written.")
        if script is None:
            return HotspotReport(mode="counters_only", total_weight=0.0, weight_unit="samples",
                                 exec_counters=counters, warnings=warnings)
        samples, mappings = parse_perf_script(script)
        recorded_ids = recorded_build_ids(data)
        if env is not None:
            if trace_output is None:
                _remove_perf_maps(samples, started, mappings)
            else:
                warnings.append("PYTHON_PERF_MAPS_KEPT: the saved capture resolves Python functions through "
                                "/tmp/perf-<pid>.map; keep those files to re-import it.")
    report = _report_from_samples(samples, mappings, caps["event"], top_k=top_k, include_system=include_system,
                                  recorded_ids=recorded_ids, attribute_library=attribute_library)
    report.exec_counters = counters
    report.warnings = warnings + report.warnings
    if call_graph == "fp" and env is None:
        report.warnings.append("CALLCHAIN_FRAME_POINTERS: frame-pointer unwinding is incomplete for code built "
                               "without -fno-omit-frame-pointer; inclusive shares may be understated.")
    return report


def _report_from_samples(samples, mappings, event: str, *, top_k: int, include_system: bool,
                         recorded_ids: dict[str, str] | None = None,
                         attribute_library: bool = False) -> HotspotReport:
    entries, total, warnings = hotspots_from_samples(samples, mappings, top_k=top_k, include_system=include_system,
                                                     recorded_ids=recorded_ids, attribute_library=attribute_library)
    if len(samples) < 200:
        warnings.append(f"INSUFFICIENT_SAMPLES: {len(samples)} samples; use a longer-lived workload or more seconds.")
    unit = "ns" if event.startswith(("cpu-clock", "task-clock")) else "events"
    return HotspotReport(mode=f"perf:{event}", total_weight=total, weight_unit=f"{unit} (sample period, {len(samples)} samples)",
                         hotspots=entries, warnings=warnings)


def parse_perf_hotspots(data: str | Path, *, top_k: int = 12, include_system: bool = False,
                        warmup_seconds: float = 0.0, sample_seconds: float | None = None) -> HotspotReport:
    """Import a saved perf.data capture as a function-level hotspot report."""
    samples, mappings = parse_perf_script(run_perf_script(Path(data)))
    samples = _window(samples, warmup_seconds, sample_seconds, already_delayed=False)
    event = samples[0].event if samples else "unknown"
    return _report_from_samples(samples, mappings, event, top_k=top_k, include_system=include_system,
                                recorded_ids=recorded_build_ids(Path(data)))


def _resolve_argv(argv: list[str], cwd: str | Path | None) -> list[str]:
    directory = Path(cwd).resolve() if cwd is not None else Path.cwd()
    binary = Path(argv[0])
    if not binary.is_absolute():
        binary = directory / binary if "/" in argv[0] else Path(shutil.which(argv[0]) or directory / binary)
    return [str(binary.resolve()), *argv[1:]]


# ---------------------------------------------------------------------------
# Exact sampled instructions (ELF)
# ---------------------------------------------------------------------------

def _unavailable(reason: str) -> HotspotReport:
    return HotspotReport(mode="perf:instructions", total_weight=0, weight_unit="samples", warnings=[reason])


def parse_perf_instruction_data(
    data: str | Path,
    binary_path: str | Path,
    *,
    warmup_seconds: float = 0.0,
    sample_seconds: float | None = None,
    top_k: int = 12,
    debug_file: str | Path | None = None,
    already_delayed: bool = False,
) -> HotspotReport:
    """Join raw perf PCs to one build-id-verified ELF via its recorded load mapping."""
    try:
        samples, mappings = parse_perf_script(run_perf_script(Path(data)))
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        return _unavailable(f"INSTRUCTION_TRACE_UNAVAILABLE: {error}")
    return instructions_from_samples(samples, mappings, binary_path, warmup_seconds=warmup_seconds,
                                     sample_seconds=sample_seconds, top_k=top_k, debug_file=debug_file,
                                     already_delayed=already_delayed, call_graph=recorded_call_graph(Path(data)),
                                     recorded_ids=recorded_build_ids(Path(data)))


def instructions_from_samples(samples, mappings, binary_path, *, warmup_seconds=0.0, sample_seconds=None,
                              top_k=12, debug_file=None, already_delayed=False,
                              call_graph: str = "none", recorded_ids: dict[str, str] | None = None) -> HotspotReport:
    """Join samples to one ELF. DWARF-unwound perf callers are reported as return
    address - 1 (to symbolize the call), so +1 restores the raw return PC; that
    PC must still end exactly at a decoded call instruction to be accepted."""
    binary = Path(binary_path).expanduser().resolve()
    machine = os.uname().machine
    architecture = {"x86_64": "x86_64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    try:
        with binary.open("rb") as stream:
            metadata = _read_image(stream, architecture)
        identity, _ = read_artifact_identity(binary, architecture)
    except (OSError, ValueError) as error:
        return _unavailable(f"ARTIFACT_IDENTITY_UNAVAILABLE: {error}")
    if metadata.format != "elf":
        return _unavailable("ARTIFACT_IDENTITY_MISMATCH: perf instruction import requires an ELF artifact.")
    samples = _window(samples, warmup_seconds, sample_seconds, already_delayed=already_delayed)
    if not samples:
        return _unavailable("INSTRUCTION_SAMPLES_UNAVAILABLE: no samples in the selected window.")
    # Only mappings of this exact path can carry its PCs, and the build-id perf
    # recorded for that path at capture time must equal the artifact's: a file
    # rebuilt in place after recording keeps its path but not its build-id.
    image_maps = [mapping for mapping in mappings if mapping.executable and _same_file(mapping.path, binary)]
    if not image_maps:
        return _unavailable("ARTIFACT_IDENTITY_MISMATCH: no recorded executable mapping of the release artifact.")
    if recorded_ids is None:
        return _unavailable("ARTIFACT_IDENTITY_UNVERIFIED: the capture's recorded build-ids could not be read "
                            "(perf buildid-list); cannot prove the samples came from this artifact.")
    recorded = {recorded_ids.get(path) for path in {mapping.path for mapping in image_maps}}
    if not all(same_build_id(item, identity) for item in recorded):
        found = ", ".join(sorted(item or "none" for item in recorded))
        return _unavailable(f"ARTIFACT_IDENTITY_MISMATCH: capture recorded build-id {found} for the artifact path, "
                            f"but {binary} has {identity}.")
    slides = {_load_slide(mapping, metadata) for mapping in image_maps}
    if None in slides or len(slides) != 1:
        return _unavailable("IMAGE_LOAD_AMBIGUOUS: multiple or unmappable runtime mappings of the artifact; "
                            "cannot apply one load slide.")
    slide = next(iter(slides))
    runtime_load_address = slide + metadata.text_address
    weights: collections.Counter = collections.Counter()
    caller_weights: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    pids = set()
    unmapped_pids = set()
    total = 0
    unjoined = 0
    for sample in samples:
        total += 1
        if not sample.frames:
            unjoined += 1
            continue
        leaf = sample.frames[0]
        mapping = _mapping_for(image_maps, sample.pid, leaf.ip, time_ns=sample.time_ns)
        if mapping is None:
            # A forked child inherits the image without new MMAP events; its PCs
            # cannot be joined, but it is still another process running the artifact.
            if leaf.dso and leaf.dso.startswith("/") and _same_file(leaf.dso, binary):
                unmapped_pids.add(sample.pid)
            continue
        pids.add(sample.pid)
        weights[leaf.ip] += 1
        native = NativeCaller(unavailable_reason="Native caller frame is unavailable (record with --call-graph dwarf)")
        if len(sample.frames) > 1:
            caller = sample.frames[1]
            if call_graph == "none":
                native = NativeCaller(unavailable_reason="Capture has no call graph")
            elif _mapping_for(image_maps, sample.pid, caller.ip, time_ns=sample.time_ns) is not None:
                return_pc = caller.ip + 1 if call_graph == "dwarf" else caller.ip
                native = NativeCaller(return_pc, identity, metadata.architecture, runtime_load_address)
            else:
                native = NativeCaller(unavailable_reason="Native caller is outside the selected artifact")
        caller_weights[leaf.ip][native] += 1
    if len(pids | unmapped_pids) > 1:
        return _unavailable("TARGET_PROCESS_AMBIGUOUS: expected one process executing the selected artifact "
                            f"(saw {len(pids | unmapped_pids)}, including forked children without load mappings).")
    entries, _, hotspot_warnings = hotspots_from_samples(samples, mappings, top_k=top_k, include_system=True)
    for entry in entries:  # Instruction heat is CPU-sample share, not wall leverage.
        entry.amdahl_speedup_if_1_5x = entry.amdahl_speedup_if_2_0x = entry.amdahl_max_ceiling = None
    warnings = ["PC_SAMPLING: perf samples identify hot instructions, not causal stalls or execution counts.",
                "AMDAHL_UNAVAILABLE: instruction heat is CPU sample share, not measured wall-clock leverage."]
    warnings += [warning for warning in hotspot_warnings if not warning.startswith("AMDAHL_")]
    if unjoined:
        warnings.append(f"UNJOINED_SAMPLES: {unjoined}/{total} samples lack a PC; kept in denominator.")
    if total < 200:
        warnings.append(f"INSUFFICIENT_SAMPLES: {total} samples in the selected window.")
    if not weights:
        warnings.append("NO_TARGET_PCS: no exact instruction samples in the selected artifact/window.")
        return HotspotReport(mode="perf:instructions", total_weight=total, weight_unit="samples",
                             hotspots=entries, warnings=warnings)
    evidence = resolve_sampled_code(
        binary, dict(weights), runtime_load_address=runtime_load_address, image_uuid=identity,
        architecture=metadata.architecture, total_sample_weight=total, debug_file=debug_file,
        caller_context_weights={pc: dict(counter) for pc, counter in caller_weights.items()},
    )
    return HotspotReport(mode="perf:instructions", total_weight=total, weight_unit="samples",
                         hotspots=entries, warnings=warnings, sampled_code=evidence)


def discover_hot_instructions_perf(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    sample_seconds: float = 1.0,
    warmup_seconds: float = 0.0,
    top_k: int = 12,
    trace_output: str | Path | None = None,
    debug_file: str | Path | None = None,
    call_graph: str = "dwarf",
    clean_outputs: list[Path] | None = None,
    timeout_s: float | None = None,
) -> HotspotReport:
    """Capture a launched process with `perf record` and resolve exact sampled release PCs."""
    if not argv:
        raise ValueError("an executable command is required")
    if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    if not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("sample_seconds must be finite and positive")
    command = _resolve_argv(argv, cwd)
    binary = Path(command[0])
    if trace_output is not None and Path(trace_output).exists():
        raise ValueError("trace_output already exists; refusing to overwrite it")
    probe_timeout = timeout_s if timeout_s is not None else max(30, warmup_seconds + sample_seconds + 10)
    counters = exec_with_counters(command, label="instruction_profile_probe", cwd=cwd,
                                  timeout_s=probe_timeout, clean_outputs=clean_outputs)
    if counters.exit_code:
        report = _unavailable(f"TARGET_FAILED: counter run exited with code {counters.exit_code}")
        report.exec_counters = counters
        return report
    if find_perf() is None:
        report = _unavailable(f"PERF_UNAVAILABLE: {install_command('perf')}, or set CPU_XRAY_PERF.")
        report.exec_counters = counters
        return report
    with tempfile.TemporaryDirectory(prefix="cpu-xray-perf-") as temporary:
        data = Path(trace_output).resolve() if trace_output is not None else Path(temporary) / "perf.data"
        _, record_warnings = record_command(command, data, cwd=cwd, sample_seconds=sample_seconds,
                                            warmup_seconds=warmup_seconds, call_graph=call_graph,
                                            clean_outputs=clean_outputs)
        if not data.exists():
            report = _unavailable("TRACE_CAPTURE_FAILED: perf wrote no data. " + " ".join(record_warnings))
        else:
            report = parse_perf_instruction_data(data, binary, warmup_seconds=warmup_seconds,
                                                 sample_seconds=sample_seconds, top_k=top_k,
                                                 debug_file=debug_file, already_delayed=True)
            report.warnings.extend(record_warnings)
    report.exec_counters = counters
    report.warnings.append("COUNTER_SCOPE: counters cover a separate whole-process run, not the instruction-sampling window.")
    return report
