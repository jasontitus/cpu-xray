"""Exact running-thread PCs from Instruments, joined to verified release code.

The derived time-profile table tags frame addresses (including PC+1 on arm64).
Only the raw time-sample user PC is an instruction address. Derived rows supply
image identity and human-readable stack names, never instruction heat.
"""
from __future__ import annotations

import collections
import math
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from .hotspot import _SYSTEM_BINS, HotspotEntry, HotspotReport, demangle_symbols, short_symbol_leaf
from .linux_perf import _inline_project_index, _is_library_source
from .profiler import exec_with_counters, safe_unlink_regular
from .sampled_code import NativeCaller, read_artifact_identity, resolve_sampled_code


class _TraceTable:
    def __init__(self, text: str):
        self.root = ET.fromstring(text)
        self.refs = {e.get("id"): e for e in self.root.iter() if e.get("id")}
        self.columns = [c.findtext("mnemonic") for c in self.root.findall(".//schema/col")]

    def resolve(self, element):
        seen = set()
        while element is not None and element.get("ref"):
            ref = element.get("ref")
            if ref in seen:
                return None
            seen.add(ref)
            element = self.refs.get(ref)
        return element

    def rows(self):
        for row in self.root.iter("row"):
            yield {name: self.resolve(value) for name, value in zip(self.columns, row)}

    def key(self, row):
        thread = row.get("thread")
        timestamp = row.get("time")
        if thread is None or timestamp is None or timestamp.text is None:
            return None
        tid = self.resolve(thread.find("tid"))
        process = self.resolve(thread.find("process"))
        pid = self.resolve(process.find("pid")) if process is not None else None
        if tid is None or pid is None:
            return None
        return pid.text, tid.text, int(timestamp.text)


def _image_identity(image):
    return tuple(image.get(key) for key in ("UUID", "arch", "load-addr")) if image is not None else None


def _is_system_image(image) -> bool:
    if image is None:
        return False
    return image.get("path", "").startswith(("/usr/lib/", "/System/")) or image.get("name") in _SYSTEM_BINS


def _native_returns(table, stack):
    """Keep raw stack return PCs and captured register values distinct."""
    addresses = table.resolve(stack.find("text-addresses")) if stack is not None else None
    try:
        returns = tuple(int(value, 0) for value in (addresses.text or "").split()) if addresses is not None else ()
        registers = tuple(int(value.text, 0) for element in stack.findall("register-content")
                          if (value := table.resolve(element)) is not None and value.text) if stack is not None else ()
    except ValueError:
        return None
    return returns, registers


def _native_caller(native, physical):
    if native is None:
        return NativeCaller(unavailable_reason="Native caller stack is invalid or conflicting")
    if physical is None or len(physical) < 2:
        return NativeCaller(unavailable_reason="Physical caller image metadata is missing or ambiguous")
    tagged_address, identity = physical[1]
    if not tagged_address or identity is None or any(value is None for value in identity):
        return NativeCaller(unavailable_reason="Physical caller image metadata is incomplete")
    try:
        # Instruments tags derived return addresses with a -1 source lookup bias.
        # Undo it ONLY to join metadata to an independently captured raw value.
        # It is never used as a sampled PC or as a disassembled callsite.
        expected_return = int(tagged_address, 0) + 1
        image_uuid, architecture, load = identity
        load = int(load, 0)
    except ValueError:
        return NativeCaller(unavailable_reason="Physical caller image metadata is invalid")
    returns, registers = native
    # ARM leaf helpers often have their caller in captured LR, absent from the
    # frame-pointer stack. A register is not accepted without this exact join
    # and the resolver's independent instruction-boundary/call validation.
    candidates = set(returns)
    if architecture in ("arm64", "arm64e"):
        candidates.update(registers)
    if expected_return <= 0 or expected_return not in candidates:
        return NativeCaller(unavailable_reason="Physical caller has no matching raw native return address")
    return NativeCaller(expected_return, image_uuid, architecture, load)


def _link_register_callers(binary_path, addresses: collections.Counter, image, total: int, debug_file) -> tuple[dict[int, tuple], str]:
    """The artifact's functions (innermost first) at each return address that a call instruction ends at."""
    report = resolve_sampled_code(
        binary_path, {address - 4: weight for address, weight in addresses.items()},
        runtime_load_address=int(image.get("load-addr"), 0), image_uuid=image.get("UUID"),
        architecture=image.get("arch"), total_sample_weight=total, debug_file=debug_file,
    )
    callers = {}
    for site in report.sites if report.available else []:
        if (site.instruction or "").split(" ")[0].split("\t")[0] in ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz"):
            chain = site.inline_frames[_inline_project_index(site.inline_frames):]
            if chain and _is_library_source(chain[0].file):
                continue  # Toolchain code compiled into the artifact: the stack already starts at its caller.
            callers[int(site.runtime_address, 16) + 4] = tuple(f.function for f in chain) or (site.symbol,)
    return callers, report.unavailable_reason


def _unavailable(reason: str) -> HotspotReport:
    return HotspotReport(mode="xctrace:instructions", total_weight=0, weight_unit="samples", warnings=[reason])


def parse_instruction_tables(raw_xml: str, profile_xml: str, binary_path: str | Path,
                             *, warmup_seconds: float = 0.0,
                             sample_seconds: float | None = None, top_k: int = 12,
                             debug_file: str | Path | None = None,
                             attribute_library: bool = False) -> HotspotReport:
    """Join raw periodic samples and image metadata by PID/TID/timestamp.

    With `attribute_library`, time in the system's libraries (`strlen`, `memmove`) is
    charged to the function of the artifact that called them.

    Warmup starts at the target's first running periodic sample, excluding
    recorder startup. Samples outside the requested window never affect heat.
    """
    if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    if sample_seconds is not None and (not math.isfinite(sample_seconds) or sample_seconds <= 0):
        raise ValueError("sample_seconds must be finite and positive")
    raw = _TraceTable(raw_xml)
    profile = _TraceTable(profile_xml)
    required = {"time", "thread", "thread-state", "cp-user-callstack", "sample-type"}
    if not required.issubset(raw.columns):
        return _unavailable("INSTRUCTION_SAMPLES_UNAVAILABLE: trace lacks the raw time-sample schema.")

    # Select by UUID, not basename: a copied artifact is valid; a rebuilt file
    # with the same path is not. Universal artifacts are resolved per trace arch.
    identities = {}
    failures = []
    for image in profile.root.iter("binary"):
        arch = image.get("arch")
        if arch and arch not in identities:
            try:
                identities[arch] = read_artifact_identity(binary_path, arch)[0].replace("-", "").lower()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                identities[arch] = None
                failures.append(str(exc))
    images = {}
    for image in profile.root.iter("binary"):
        uuid = image.get("UUID", "").replace("-", "").lower()
        if uuid and uuid == identities.get(image.get("arch")):
            images[id(image)] = image
    if not images:
        detail = "; ".join(dict.fromkeys(failures))
        return _unavailable("ARTIFACT_IDENTITY_MISMATCH: no sampled image matches the release artifact UUID/architecture. " + detail)

    derived = {}
    physical_callers = {}
    pids = set()
    for row in profile.rows():
        key = profile.key(row)
        stack = row.get("stack")
        if key is None or stack is None:
            continue
        frames = [profile.resolve(f) for f in stack.findall("frame")]
        physical = tuple((f.get("addr"), _image_identity(profile.resolve(f.find("binary"))))
                         for f in frames if f is not None and f.get("inlined") != "true")
        if any(f is None for f in frames):
            physical = None
        if key in physical_callers and physical_callers[key] != physical:
            physical_callers[key] = None
        else:
            physical_callers[key] = physical
        frames = [f for f in frames if f is not None]
        if not frames:
            continue
        frame_images = [profile.resolve(f.find("binary")) for f in frames]
        if any(id(image) in images for image in frame_images):
            pids.add(key[0])
        leaf_image = frame_images[0]
        leaf_physical = next((i for i, frame in enumerate(frames)
                              if frame.get("inlined") != "true"), len(frames))
        names = tuple(f.get("name", "?") for f in frames)
        helper = called_from = None
        if attribute_library and _is_system_image(leaf_image):
            # The images say who called: a name alone would not. An inlined frame may be the toolchain's.
            called = next((i for i, image in enumerate(frame_images) if not _is_system_image(image)), len(frames))
            owner = next((i for i in range(called, len(frames)) if frames[i].get("inlined") != "true"), None)
            if owner is not None and id(frame_images[called]) in images and id(frame_images[owner]) in images:
                helper, names, leaf_image = names[called - 1], names[owner:], frame_images[owner]
                leaf_physical = len(frames)
                called_from = frames[owner].get("addr")
        record = (names, leaf_image, tuple(f.get("name", "?") for f in frames[leaf_physical + 1:]), helper, called_from)
        previous = derived.get(key)
        if key in derived and (previous is None or previous[0] != record[0]
                               or previous[2:] != record[2:]
                               or _image_identity(previous[1]) != _image_identity(leaf_image)):
            derived[key] = None
        else:
            derived[key] = record
    if len(pids) != 1:
        return _unavailable("TARGET_PROCESS_AMBIGUOUS: expected one process executing the selected artifact.")
    target_pid = next(iter(pids))

    samples = {}
    native_stacks = {}
    conflicting = set()
    for row in raw.rows():
        state = row.get("thread-state")
        kind = row.get("sample-type")
        if state is None or state.text != "Running" or kind is None or kind.text != "0":
            continue  # Timer Fired only: stackshots and blocked observations are not CPU samples.
        key = raw.key(row)
        if key is None or key[0] != target_pid:
            continue
        stack = row.get("cp-user-callstack")
        pc_element = raw.resolve(stack.find("text-address")) if stack is not None else None
        pc = int(pc_element.text, 0) if pc_element is not None and pc_element.text else None
        native = _native_returns(raw, stack)
        if key in native_stacks and native_stacks[key] != native:
            native_stacks[key] = None
        else:
            native_stacks[key] = native
        if key in samples and samples[key] != pc:
            conflicting.add(key)
        samples[key] = pc
    if not samples:
        return _unavailable("INSTRUCTION_SAMPLES_UNAVAILABLE: no running periodic samples for the target process.")
    start = min(key[2] for key in samples) + int(warmup_seconds * 1e9)
    end = start + int(sample_seconds * 1e9) if sample_seconds is not None else None
    weights = collections.Counter()
    caller_context_weights = collections.defaultdict(collections.Counter)
    attribution = collections.Counter()
    exclusive = collections.Counter()
    inclusive = collections.Counter()
    callers = collections.defaultdict(collections.Counter)
    symbol_images = {}
    used_images = {}
    links = collections.Counter()
    linked_image = None
    total = missing = 0
    latest = max(key[2] for key in samples)
    for key, pc in samples.items():
        if key[2] < start or (end is not None and key[2] >= end):
            continue
        total += 1
        record = derived.get(key)
        if pc is None or record is None or key in conflicting:
            missing += 1
            continue
        names, image, caller_names, helper, called_from = record
        image_name = image.get("name", "?") if image is not None else "?"
        in_target = id(image) in images and helper is None  # whether the PC itself is in the artifact
        # `strlen` keeps no frame on arm64: its caller is only in the link register, and the stack starts one call higher.
        link = ()
        if helper is not None and image.get("arch") in ("arm64", "arm64e") and native_stacks[key]:
            load, known = int(image.get("load-addr"), 0), int(called_from or "0", 0) + 1
            link = tuple(sorted({value for value in native_stacks[key][1] if value > load and value != known}))
            links.update(link)
            linked_image = image
        attribution[(pc, names, caller_names, image_name, in_target, helper, link)] += 1
        if in_target:
            identity = (image.get("UUID"), image.get("arch"), image.get("load-addr"))
            used_images[identity] = image
            weights[pc] += 1
            native = _native_caller(native_stacks[key], physical_callers.get(key))
            caller_context_weights[pc][native] += 1
    if len(used_images) > 1:
        return _unavailable("IMAGE_LOAD_AMBIGUOUS: multiple runtime mappings of the artifact; cannot apply one ASLR slide.")
    warnings = ["PC_SAMPLING: running periodic samples identify hot instructions, not causal stalls or execution counts."]
    if missing:
        warnings.append(f"UNJOINED_SAMPLES: {missing}/{total} samples lack unambiguous PC/image metadata; kept in denominator.")
    if total < 200:
        warnings.append(f"INSUFFICIENT_SAMPLES: {total} running samples in the selected window.")
    if end is not None and latest < end - 10_000_000:
        warnings.append("SHORT_CAPTURE: target samples do not cover the requested post-warmup interval.")
    # CPU-time shares across threads are not a wall-clock critical path.
    warnings.append("AMDAHL_UNAVAILABLE: instruction heat is CPU sample share, not measured wall-clock leverage.")
    evidence = None
    if used_images:
        image = next(iter(used_images.values()))
        evidence = resolve_sampled_code(
            binary_path, dict(weights), runtime_load_address=int(image.get("load-addr"), 0),
            image_uuid=image.get("UUID"), architecture=image.get("arch"), total_sample_weight=total,
            debug_file=debug_file, caller_context_weights=dict(caller_context_weights),
        )
    else:
        warnings.append("NO_TARGET_PCS: no exact instruction samples in the selected artifact/window.")
    # Only verified DWARF inline ancestry can move library leaf heat into a
    # project owner. Trace names alone never establish library ownership.
    sites = {int(site.runtime_address, 16): site for site in evidence.sites} if evidence and evidence.available else {}
    helpers = collections.defaultdict(collections.Counter)
    locations = collections.defaultdict(collections.Counter)
    linked = {}
    if links:
        linked, reason = _link_register_callers(binary_path, links, linked_image, total, debug_file)
        if reason and not reason.startswith("No "):  # "No sampled PCs": the registers held no such address
            warnings.append(f"LIBRARY_CALLER_UNVERIFIED: a function that calls the system library may be missing: {reason}.")
    for (pc, names, caller_names, image_name, target, helper, link), weight in attribution.items():
        direct = {linked[address] for address in link if address in linked}
        if len(direct) == 1:
            names = (*direct.pop(), *names)
        if helper is not None:
            helpers[names[0]][helper] += weight
        site = sites.get(pc) if target else None
        chain = site.inline_frames if site else []
        skip = _inline_project_index(chain)
        if skip:
            owner = chain[skip]
            names = tuple(frame.function for frame in chain[skip:]) + caller_names
            helpers[owner.function][chain[0].function] += weight
            locations[owner.function][f"{Path(owner.file).name}:{owner.line}"] += weight
        exclusive[names[0]] += weight
        inclusive.update({name: weight for name in set(names)})
        callers[names[0]][names[1] if len(names) > 1 else "(root)"] += weight
        symbol_images[names[0]] = image_name
    names = set(exclusive) | set(inclusive) | {name for counts in callers.values() for name in counts}
    names.update(helper for counts in helpers.values() for helper in counts)
    demangled = demangle_symbols(list(names))
    entries = []
    for rank, (name, weight) in enumerate(exclusive.most_common(top_k), 1):
        caller = callers[name].most_common(1)[0][0]
        entries.append(HotspotEntry(
            rank=rank, symbol=name, demangled=demangled.get(name, name),
            bare_name=short_symbol_leaf(demangled.get(name, name)), binary=symbol_images[name],
            exclusive_pct=100 * weight / total, inclusive_pct=100 * inclusive[name] / total,
            exclusive_weight=weight, inclusive_weight=inclusive[name], top_caller=demangled.get(caller, caller),
            source_location=locations[name].most_common(1)[0][0] if locations[name] else None,
            inlined_library_helpers=[
                {"function": demangled.get(helper, helper), "exclusive_pct": 100 * value / total}
                for helper, value in helpers[name].most_common()
            ],
            amdahl_speedup_if_1_5x=None, amdahl_speedup_if_2_0x=None, amdahl_max_ceiling=None,
        ))
    return HotspotReport(mode="xctrace:instructions", total_weight=total, weight_unit="samples",
                         hotspots=entries, warnings=warnings, sampled_code=evidence)


# The first use after a boot loads all of Instruments: over 30 s on a busy Mac.
_INSTRUMENTS_GRACE_S = 120


def _export(trace_path: str | Path, schema: str) -> str:
    result = subprocess.run(
        ["xcrun", "xctrace", "export", "--input", str(trace_path), "--xpath",
         f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'],
        capture_output=True, text=True, timeout=_INSTRUMENTS_GRACE_S,
    )
    if result.returncode:
        raise RuntimeError(f"xctrace export {schema} failed: {result.stderr.strip()}")
    return result.stdout


def parse_instruction_trace(trace_path, binary_path, *, warmup_seconds=0.0, sample_seconds=None,
                            top_k=12, debug_file: str | Path | None = None, attribute_library: bool = False):
    try:
        return parse_instruction_tables(_export(trace_path, "time-sample"), _export(trace_path, "time-profile"),
                                        binary_path, warmup_seconds=warmup_seconds,
                                        sample_seconds=sample_seconds, top_k=top_k, debug_file=debug_file,
                                        attribute_library=attribute_library)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ET.ParseError) as exc:
        return _unavailable(f"INSTRUCTION_TRACE_UNAVAILABLE: {exc}")


def discover_hot_instructions_live(argv: list[str], *, cwd=None, sample_seconds=1,
                                   warmup_seconds=0.0, top_k=12, trace_output=None,
                                  debug_file: str | Path | None = None,
                                  call_graph: str = "dwarf",
                                  clean_outputs: list[Path] | None = None,
                                  timeout_s: float | None = None,
                                  attribute_library: bool = False) -> HotspotReport:
    """Capture a launched process with Time Profiler (macOS) or perf (Linux); never sample a shell substitute.

    `attribute_library` applies to macOS only (see `parse_instruction_tables`).
    """
    if platform.system() == "Linux":
        from .linux_perf import discover_hot_instructions_perf

        return discover_hot_instructions_perf(argv, cwd=cwd, sample_seconds=sample_seconds,
                                              warmup_seconds=warmup_seconds, top_k=top_k,
                                              trace_output=trace_output, debug_file=debug_file,
                                              call_graph=call_graph, clean_outputs=clean_outputs,
                                              timeout_s=timeout_s)
    if not argv:
        raise ValueError("an executable command is required")
    if not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    if not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("sample_seconds must be finite and positive")
    directory = Path(cwd).resolve() if cwd is not None else Path.cwd()
    binary = Path(argv[0])
    if not binary.is_absolute():
        binary = directory / binary if "/" in argv[0] else Path(shutil.which(argv[0]) or directory / binary)
    binary = binary.resolve()
    command = [str(binary), *argv[1:]]
    if trace_output is not None and Path(trace_output).exists():
        raise ValueError("trace_output already exists; refusing to overwrite it")
    probe_timeout = timeout_s if timeout_s is not None else max(30, warmup_seconds + sample_seconds + 10)
    counters = exec_with_counters(command, label="instruction_profile_probe", cwd=directory,
                                  timeout_s=probe_timeout,
                                  clean_outputs=clean_outputs)
    if counters.exit_code:
        report = _unavailable(f"TARGET_FAILED: counter run exited with code {counters.exit_code}")
        report.exec_counters = counters
        return report
    with tempfile.TemporaryDirectory(prefix="cpu-xray-instructions-") as temporary:
        trace = Path(trace_output).resolve() if trace_output is not None else Path(temporary) / "capture.trace"
        duration = warmup_seconds + sample_seconds + 2  # allow recorder/launch startup before first periodic sample
        result = None
        failure = ""
        if clean_outputs:
            for out_p in clean_outputs:
                safe_unlink_regular(out_p)
        try:
            result = subprocess.run(
                ["xcrun", "xctrace", "record", "--template", "Time Profiler", "--time-limit", f"{duration:g}s",
                 "--output", str(trace), "--launch", "--", *command], cwd=str(directory),
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=duration + _INSTRUMENTS_GRACE_S,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            failure = f"TRACE_CAPTURE_FAILED: {exc}"
        if not trace.exists():
            detail = failure or f"TRACE_CAPTURE_FAILED: exit={result.returncode}; {result.stderr.strip()}"
            report = _unavailable(detail)
        else:
            report = parse_instruction_trace(trace, binary, warmup_seconds=warmup_seconds,
                                             sample_seconds=sample_seconds, top_k=top_k, debug_file=debug_file,
                                             attribute_library=attribute_library)
            if failure:
                report.warnings.append(failure)
            elif result is not None and result.returncode:
                reason = None
                try:
                    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                                         capture_output=True, text=True, timeout=15)
                    reason = ET.fromstring(toc.stdout).findtext(".//end-reason") if toc.returncode == 0 else None
                except (OSError, subprocess.TimeoutExpired, ET.ParseError) as exc:
                    report.warnings.append(f"CAPTURE_STATUS_UNAVAILABLE: {exc}")
                if reason == "Time limit reached":
                    report.warnings.append("CAPTURE_TIME_LIMIT: Instruments stopped the launched profiling process at the recording limit.")
                else:
                    report.warnings.append(f"TRACE_CAPTURE_FAILED: exit={result.returncode}; {result.stderr.strip()}")
    report.exec_counters = counters
    report.warnings.append("COUNTER_SCOPE: counters cover a separate whole-process run, not the instruction-sampling window.")
    return report
