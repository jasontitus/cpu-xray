"""Sample-weighted CFG candidates from retained, identity-verified release code.

PC heat is not branch-edge frequency or an observed execution path. No synthetic
code, guessed source identity, or straight-line fallback is used here.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from . import sampled_code as sampled

# Sampled-instruction capture modes: macOS Time Profiler and Linux perf.
INSTRUCTION_PROFILE_MODES = frozenset({"xctrace:instructions", "perf:instructions"})


@dataclass
class SampledRegion:
    available: bool = False
    unavailable_reason: str = ""
    isa: str = ""
    matched_symbol: str = ""
    asm_lines: list[str] = field(default_factory=list)
    loop_insns: list[str] = field(default_factory=list)
    selection_method: str = "unavailable"
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Instruction:
    address: int
    size: int
    text: str


_LIMITS = {"max_cycle_blocks": 96, "max_cycle_instructions": 2048,
           "max_search_states": 100_000, "max_states_per_anchor": 10_000,
           "max_unique_cycles": 4096}
_PREFIXES = {"rep", "repe", "repz", "repne", "repnz", "bnd", "notrack",
             "lock", "data16", "addr32", "rex64"}
_COUNTER_BRANCHES = {"loop", "loope", "loopne", "loopz", "loopnz"}
_UNKNOWN_TRANSFERS = {"eret", "eretaa", "eretab", "drps", "svc", "hvc", "smc",
                      "udf", "syscall", "sysenter", "sysexit", "sysret", "sysretq",
                      "int", "int3", "into", "iret", "iretd", "iretq", "lcall",
                      "ljmp", "xbegin", "xabort", "rsm"}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {value}")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _address(value: Any, name: str) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"0x[0-9a-fA-F]+", value):
        raise ValueError(f"{name} must be a hexadecimal address")
    return int(value, 16)


def _same_number(actual: float, expected: float, name: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Inconsistent {name}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _clean(text: str) -> str:
    # Demangled annotations may contain nested C++ template brackets.
    text = re.sub(r"\s+<.*>", "", text)
    return re.sub(r"(?:;.*|//.*|\s+#\s+.*)$", "", text).strip()


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _split_instruction(text: str) -> tuple[str, str]:
    words = text.split(None, 1)
    while words and words[0].lower() in _PREFIXES:
        words = words[1].split(None, 1) if len(words) == 2 else []
    return (words[0].lower(), words[1] if len(words) == 2 else "") if words else ("", "")


def _flow(text: str) -> str:
    from .ir_asm_analyzer import _asm_control_flow

    op, _ = _split_instruction(text)
    if not op or op in _UNKNOWN_TRANSFERS:
        return "unknown"
    if op in ("b.al", "b.nv"):
        return "jump"
    if op in ("loopz", "loopnz"):
        return "conditional"
    return _asm_control_flow(op)


def _target(text: str) -> int | None:
    # Objdump prints absolute branch destinations. Registers, memory operands,
    # relative expressions and symbol-only destinations are not guessed.
    _, operands = _split_instruction(text)
    operand = operands.rsplit(",", 1)[-1].strip()
    if re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", operand):
        return int(operand, 16)
    return None


def _decode(text: str, metadata: sampled._MachO) -> tuple[dict[int, _Instruction], dict[int, str]]:
    instructions: dict[int, _Instruction] = {}
    symbols: dict[int, str] = {}
    seen = set()
    for line in text.splitlines():
        header = sampled._SYMBOL.match(line)
        if header:
            address = int(header[1], 16)
            if address in symbols:
                raise ValueError("Duplicate native symbol boundary in disassembly")
            if header[2] not in metadata.section_names:
                symbols[address] = header[2]
            continue
        match = sampled._INSTRUCTION.match(line)
        if not match:
            continue
        address = int(match[1], 16)
        if address in seen:
            raise ValueError("Duplicate instruction address in disassembly")
        seen.add(address)
        raw = match[2]
        if metadata.architecture.startswith("arm64"):
            encoding = re.match(r"^(?:[0-9a-fA-F]{8}|(?:[0-9a-fA-F]{2}\s+){3}[0-9a-fA-F]{2})\s+(\S.*)$", raw)
            size = 4
        else:
            encoding = sampled._RAW_BYTES.match(raw)
            size = len(encoding[1].split()) if encoding else 0
        if not encoding:
            raise ValueError("Instruction sizes unavailable in release disassembly")
        instruction = encoding[1] if metadata.architecture.startswith("arm64") else encoding[2]
        if instruction.startswith((".", "<unknown>", "unknown")):
            continue
        if not any(start <= address and address + size <= end for start, end in metadata.executable_ranges):
            raise ValueError("Disassembled instruction outside executable sections")
        if metadata.architecture.startswith("arm64") and address % 4:
            raise ValueError("Unaligned AArch64 instruction boundary")
        instructions[address] = _Instruction(address, size, instruction)
    previous_end = -1
    for address in sorted(instructions):
        if address < previous_end:
            raise ValueError("Overlapping instruction boundaries in disassembly")
        previous_end = address + instructions[address].size
    return instructions, symbols


def _function_bounds(address: int, metadata: sampled._MachO, symbols: dict[int, str]) -> tuple[int, int, str] | None:
    if metadata.function_ranges:
        index = bisect_right(metadata.function_ranges, (address, float("inf")))
        if index:
            start, end = metadata.function_ranges[index - 1]
            if start <= address < end and start in symbols:
                return start, end, symbols[start]
        return None
    index = bisect_right(metadata.function_starts, address)
    if not index:
        return None
    start = metadata.function_starts[index - 1]
    if start not in symbols:
        return None
    for section_start, section_end in metadata.executable_ranges:
        if section_start <= start <= address < section_end:
            end = min(section_end, metadata.function_starts[index]) if index < len(metadata.function_starts) else section_end
            if address < end:
                return start, end, symbols[start]
    return None


def _cfg(instructions: list[_Instruction]) -> tuple[dict[int, list[_Instruction]], dict[int, list[int]], list[int]]:
    by_address = {item.address: item for item in instructions}
    leaders = {instructions[0].address}
    excluded = []
    for index, item in enumerate(instructions):
        flow = _flow(_clean(item.text))
        next_address = item.address + item.size
        if flow in ("jump", "conditional"):
            target = _target(_clean(item.text))
            if target in by_address:
                leaders.add(target)
            else:
                excluded.append(item.address)
        elif flow == "unknown":
            excluded.append(item.address)
        if index + 1 < len(instructions) and (flow or instructions[index + 1].address != next_address):
            leaders.add(instructions[index + 1].address)
    blocks: dict[int, list[_Instruction]] = {}
    block = []
    for item in instructions:
        if item.address in leaders:
            block = []
            blocks[item.address] = block
        block.append(item)
    successors = {}
    for start, block in blocks.items():
        last = block[-1]
        text = _clean(last.text)
        flow = _flow(text)
        fallthrough = last.address + last.size
        targets = []
        if flow in ("jump", "conditional"):
            target = _target(text)
            # An unknown transfer cannot supply even a guessed fallthrough edge.
            if target is not None and not (
                    instructions[0].address <= target < instructions[-1].address + instructions[-1].size
                    and target not in by_address):
                if target in blocks:
                    targets.append(target)
                if flow == "conditional" and fallthrough in blocks:
                    targets.append(fallthrough)
        elif flow not in ("return", "stop", "unknown") and fallthrough in blocks:
            targets.append(fallthrough)
        successors[start] = list(dict.fromkeys(targets))
    return blocks, successors, excluded


def _best_cycle(blocks: dict[int, list[_Instruction]], successors: dict[int, list[int]],
                weights: dict[int, float]) -> tuple[tuple[int, ...], float, dict[str, Any]]:
    block_weight = {start: math.fsum(weights.get(item.address, 0.0) for item in block)
                    for start, block in blocks.items()}
    anchors = sorted((start for start, weight in block_weight.items() if weight > 0),
                     key=lambda start: (-block_weight[start], start))
    ordered = {start: sorted(targets, key=lambda target: (-block_weight[target], target))
               for start, targets in successors.items()}
    best: tuple[int, ...] = ()
    best_weight = 0.0
    seen_cycles = set()
    states = 0
    truncated = False
    searched_anchors = 0
    for anchor in anchors:
        if states >= _LIMITS["max_search_states"] or len(seen_cycles) >= _LIMITS["max_unique_cycles"]:
            truncated = True
            break
        searched_anchors += 1
        # Iterative DFS avoids recursion limits on large release functions. Every
        # path is simple; closing it must be a real CFG edge back to its anchor.
        path = [anchor]
        visited = {anchor}
        stack = [iter(ordered[anchor])]
        count = len(blocks[anchor])
        anchor_states = 0
        while stack:
            if (states >= _LIMITS["max_search_states"] or
                    anchor_states >= _LIMITS["max_states_per_anchor"] or
                    len(seen_cycles) >= _LIMITS["max_unique_cycles"]):
                truncated = True
                break
            target = next(stack[-1], None)
            if target is None:
                stack.pop()
                removed = path.pop()
                visited.remove(removed)
                count -= len(blocks[removed])
                continue
            states += 1
            anchor_states += 1
            if target == anchor:
                if count > _LIMITS["max_cycle_instructions"]:
                    truncated = True
                    continue
                minimum = path.index(min(path))
                cycle = tuple(path[minimum:] + path[:minimum])
                if cycle in seen_cycles:
                    continue
                seen_cycles.add(cycle)
                weight = math.fsum(block_weight[start] for start in cycle)
                if weight > best_weight or (weight == best_weight and (not best or cycle < best)):
                    best, best_weight = cycle, weight
            elif target not in visited:
                if (len(path) >= _LIMITS["max_cycle_blocks"] or
                        count + len(blocks[target]) > _LIMITS["max_cycle_instructions"]):
                    truncated = True
                    continue
                path.append(target)
                visited.add(target)
                count += len(blocks[target])
                stack.append(iter(ordered[target]))
    return best, best_weight, {"limits": dict(_LIMITS), "states_examined": states,
                              "unique_cycles_examined": len(seen_cycles),
                              "sampled_anchors": len(anchors), "anchors_searched": searched_anchors,
                              "search_truncated": truncated}


def _validate_sites(report: dict[str, Any], metadata: sampled._MachO) -> tuple[dict[int, float], dict[int, dict[str, Any]]]:
    total = _number(report.get("total_sample_weight"), "total_sample_weight")
    mapped = _number(report.get("mapped_sample_weight"), "mapped_sample_weight")
    load = _address(report.get("runtime_load_address"), "runtime_load_address")
    sites = report.get("sites")
    if not isinstance(sites, list) or not sites:
        raise ValueError("No sampled instruction sites")
    weights = {}
    by_object = {}
    for site in sites:
        if not isinstance(site, dict):
            raise ValueError("Malformed sampled instruction site")
        runtime = _address(site.get("runtime_address"), "runtime_address")
        address = _address(site.get("object_address"), "object_address")
        if address != runtime - load + metadata.text_address:
            raise ValueError("Inconsistent ASLR object-PC translation")
        if runtime in weights or address in by_object:
            raise ValueError("Duplicate sampled PC; weights must belong once to each PC")
        weight = _number(site.get("sample_weight"), "sample_weight")
        _same_number(_number(site.get("sample_pct"), "sample_pct"),
                     100.0 * weight / total if total else 0.0, "sample percentage")
        if site.get("instruction") is not None and (not isinstance(site["instruction"], str) or not site["instruction"].strip()):
            raise ValueError("Malformed sampled instruction")
        frames = site.get("inline_frames")
        if not isinstance(frames, list):
            raise ValueError("Malformed DWARF inline frames")
        for frame in frames:
            if (not isinstance(frame, dict) or
                    not all(isinstance(frame.get(key), str) for key in ("function", "file")) or
                    not all(type(frame.get(key)) is int and frame[key] >= 0 for key in ("line", "column"))):
                raise ValueError("Malformed DWARF inline frame")
        context = site.get("context")
        if not isinstance(context, list):
            raise ValueError("Malformed sampled instruction context")
        context_addresses = set()
        for item in context:
            if not isinstance(item, dict) or not isinstance(item.get("instruction"), str):
                raise ValueError("Malformed sampled instruction context")
            context_address = _address(item.get("address"), "context address")
            if context_address in context_addresses:
                raise ValueError("Duplicate instruction in sampled context")
            context_addresses.add(context_address)
        callers = site.get("caller_contexts", [])
        if not isinstance(callers, list):
            raise ValueError("Malformed native caller contexts")
        caller_weights = []
        for caller in callers:
            if not isinstance(caller, dict):
                raise ValueError("Malformed native caller context")
            caller_weight = _number(caller.get("sample_weight"), "caller sample_weight")
            _same_number(_number(caller.get("sample_pct"), "caller sample_pct"),
                         100.0 * caller_weight / total if total else 0.0, "caller sample percentage")
            caller_weights.append(caller_weight)
        if math.fsum(caller_weights) > weight + 1e-9:
            raise ValueError("Native caller weights exceed their sampled leaf weight")
        weights[runtime] = weight
        by_object[address] = site
    observed = math.fsum(weights.values())
    if observed > total + 1e-9 or mapped > total + 1e-9:
        raise ValueError("Sampled weights exceed the workload denominator")
    _same_number(mapped, math.fsum(site["sample_weight"] for site in sites if site.get("instruction") is not None),
                 "mapped sample weight")
    for key in ("source_sample_weight", "inline_sample_weight", "contextual_sample_weight"):
        if key in report and _number(report[key], key) > mapped + 1e-9:
            raise ValueError(f"Inconsistent {key}")
    for key, predicate in (
        ("source_sample_weight", lambda frames: bool(frames and frames[0]["file"] not in ("", "??") and frames[0]["line"] > 0)),
        ("inline_sample_weight", lambda frames: len(frames) >= 2),
    ):
        if key in report:
            expected = math.fsum(site["sample_weight"] for site in sites
                                 if site.get("instruction") is not None and predicate(site["inline_frames"]))
            _same_number(report[key], expected, key)
    return weights, by_object


def _match_sites(sites: list[sampled.SampledInstruction], function_name: str, source: Path,
                 source_span: tuple[int, int] | None) -> tuple[dict[int, float], str, Path]:
    paths = {}
    frames = []
    source_is_directory = source.is_dir()
    for site in sites:
        if site.instruction is None or site.sample_weight <= 0:
            continue
        for frame in site.inline_frames:
            if not frame.file or not Path(frame.file).is_absolute() or frame.line <= 0 or frame.function in ("", "??"):
                continue
            if frame.file not in paths:
                paths[frame.file] = Path(frame.file).resolve()
            path = paths[frame.file]
            if path == source or (source_is_directory and path.is_relative_to(source)):
                frames.append((site, frame, path))
    selector = re.fullmatch(r"(.+):(\d+)", function_name)
    resolved_name, resolved_source = function_name, source
    if selector:
        filename, line = selector[1], int(selector[2])
        if not line:
            raise ValueError("Sampled file:line selector requires a positive line")
        selector_path = Path(filename).expanduser()
        explicit = selector_path.is_absolute() or filename.startswith(("./", "../"))
        absolute = selector_path.resolve() if explicit else None
        suffix = selector_path.parts
        identities = {(path, frame.function) for _, frame, path in frames
                      if frame.line == line and (path == absolute if explicit else
                                                 bool(suffix) and path.parts[-len(suffix):] == suffix)}
        if not identities:
            raise ValueError("Requested file:line is unavailable: no exact sampled verified DWARF line; unsampled lines are not inferred")
        if len(identities) != 1:
            raise ValueError("Ambiguous sampled file:line identity: multiple verified files/functions match")
        resolved_source, resolved_name = next(iter(identities))
    elif source_is_directory:
        identities = {path for _, frame, path in frames if frame.function == function_name}
        if len(identities) != 1:
            raise ValueError("Named sampled target requires one verified source file")
        resolved_source = next(iter(identities))
    matched = {int(site.object_address, 16): site.sample_weight for site, frame, path in frames
               if frame.function == resolved_name and path == resolved_source
               and (source_span is None or source_span[0] <= frame.line <= source_span[1])}
    if not matched:
        raise ValueError("No sampled PCs match the requested function/source in verified DWARF")
    return matched, resolved_name, resolved_source


def select_sampled_region(profile_path: str | Path, function_name: str, source_path: str | Path,
                          isa: str, *, source_span: tuple[int, int] | None = None,
                          require_cycle: bool = True) -> SampledRegion:
    """Select a verified native enclosure or a bounded sample-weighted cycle.

    Inline attribution is re-resolved against verified DWARF; the current source
    tree's correspondence to the release build remains explicitly unverified.
    With require_cycle=True, calls stay in the unsupported cycle payload.
    """
    result = SampledRegion(isa=isa, provenance={
        "evidence_kind": "retained_release_sampled_instructions",
        "source_build_correspondence": "unverified",
        "path_evidence": "sample-weighted candidate cycle; not a measured execution path",
        "branch_edge_frequencies": "unavailable",
        "limitations": (
            "PC samples do not establish branch-edge frequencies or an executed path. "
            "Current source/build correspondence is unverified. "
            "Bounded cycle search does not prove a global hottest cycle. "
            "Calls remain unsupported; a cycle containing calls is not rankable. "
            "File:line selectors require an exact sampled DWARF line; unsampled lines are unavailable."
        ),
        "profile_path": str(Path(profile_path).expanduser().resolve()),
    })
    if not require_cycle:
        result.provenance.update({
            "path_evidence": "verified native enclosure; no execution path inferred",
            "cycle_search_performed": False,
            "limitations": (
                "PC samples do not establish branch-edge frequencies or an executed path. "
                "Current source/build correspondence is unverified. "
                "Native enclosure counts are not exclusive inline-symbol counts. "
                "Calls are not expanded or costed; no cycle is searched or ranked. "
                "File:line selectors require an exact sampled DWARF line; unsampled lines are unavailable."
            ),
        })
    try:
        if not isinstance(function_name, str) or not function_name:
            raise ValueError("Requested function identity is missing")
        if source_span is not None and (not isinstance(source_span, tuple) or len(source_span) != 2 or
                any(type(value) is not int for value in source_span) or not 0 < source_span[0] <= source_span[1]):
            raise ValueError("Invalid requested source span")
        source = Path(source_path).expanduser().resolve()
        document = json.loads(Path(profile_path).expanduser().read_text(), object_pairs_hook=_unique_object,
                              parse_constant=_nonfinite)
        if not isinstance(document, dict) or document.get("mode") not in INSTRUCTION_PROFILE_MODES:
            raise ValueError("Expected discover --instructions JSON evidence")
        report = document.get("sampled_code")
        if not isinstance(report, dict) or report.get("available") is not True:
            raise ValueError("Sampled instruction evidence is unavailable")
        architecture = report.get("architecture")
        expected_isa = {"arm64": "aarch64", "arm64e": "aarch64", "x86_64": "x86_64", "x86_64h": "x86_64"}.get(architecture)
        if expected_isa is None or isa != expected_isa:
            raise ValueError("Requested ISA does not match the sampled artifact architecture")
        if not isinstance(report.get("artifact_path"), str) or not report["artifact_path"]:
            raise ValueError("Retained release artifact path is missing")
        artifact = Path(report["artifact_path"]).expanduser().resolve()
        digest = _sha256(artifact)
        if digest != report.get("artifact_sha256"):
            raise ValueError("Retained release artifact SHA256 mismatch")
        with artifact.open("rb") as stream:
            metadata = sampled._read_image(stream, architecture)
        if not isinstance(report.get("image_uuid"), str):
            raise ValueError("Malformed sampled image UUID/build-id")
        if metadata.image_uuid != sampled.normalize_image_id(report.get("image_uuid", "")):
            raise ValueError("Retained release image UUID/build-id mismatch")
        debug_path = report.get("debug_artifact_path", "")
        if not isinstance(debug_path, str):
            raise ValueError("Malformed DWARF artifact path")
        if debug_path:
            debug, debug_metadata, debug_digest = sampled._select_debug_artifact(
                Path(debug_path).expanduser().resolve(), architecture, metadata.image_uuid)
            if debug_digest != report.get("debug_artifact_sha256") or debug_metadata.image_uuid != report.get("debug_image_uuid"):
                raise ValueError("Retained DWARF artifact SHA256/UUID mismatch")
        else:
            if report.get("debug_artifact_sha256") or report.get("debug_image_uuid"):
                raise ValueError("DWARF identity supplied without its retained artifact")
            debug = None
        weights, sites = _validate_sites(report, metadata)
        if "total_weight" in document:
            _same_number(_number(document["total_weight"], "total_weight"), report["total_sample_weight"],
                         "workload sample denominator")
        result.provenance.update({"artifact": str(artifact), "artifact_sha256": digest,
                                  "image_uuid": metadata.image_uuid, "architecture": architecture,
                                  "runtime_load_address": report["runtime_load_address"],
                                  "debug_artifact_path": str(debug) if debug else "",
                                  "debug_artifact_sha256": report.get("debug_artifact_sha256", ""),
                                  "dwarf_identity": "re-resolved against UUID/architecture-verified artifact",
                                  "total_sample_weight": report["total_sample_weight"],
                                  "mapped_sample_weight": report["mapped_sample_weight"]})
        # Re-resolution is mandatory: a JSON inline function/file is not itself
        # identity evidence. Separate debug mismatches cannot fall back to a binary.
        fresh = sampled.resolve_sampled_code(
            artifact, weights, runtime_load_address=_address(report["runtime_load_address"], "runtime_load_address"),
            image_uuid=metadata.image_uuid, architecture=architecture,
            total_sample_weight=report["total_sample_weight"], debug_file=debug or artifact)
        if not fresh.available or fresh.artifact_sha256 != digest:
            raise ValueError(f"Release instruction re-resolution failed: {fresh.unavailable_reason}")
        if debug is not None and fresh.debug_artifact_sha256 != report["debug_artifact_sha256"]:
            raise ValueError("DWARF artifact changed during re-resolution")
        metadata.function_bounds_provenance = fresh.function_bounds_provenance
        metadata.function_ranges = fresh.function_bounds_provenance.get("ranges", [])
        result.provenance["function_bounds"] = metadata.function_bounds_provenance
        for site in fresh.sites:
            address = _address(site.object_address, "re-resolved object address")
            saved = sites[address]
            if ((site.instruction is None) != (saved.get("instruction") is None) or
                    (site.instruction is not None and _normalized(site.instruction) != _normalized(saved["instruction"]))):
                raise ValueError("Sampled instruction does not match the retained release instruction boundary")
            saved_context = [(_address(item["address"], "context address"), _normalized(item["instruction"]))
                             for item in saved["context"]]
            current_context = [(_address(item.address, "context address"), _normalized(item.instruction))
                               for item in site.context]
            if saved_context != current_context:
                raise ValueError("Sampled instruction context is inconsistent with the retained release artifact")
            saved_frames = [(frame["function"], frame["file"], frame["line"], frame["column"])
                            for frame in saved["inline_frames"]]
            current_frames = [(frame.function, frame.file, frame.line, frame.column) for frame in site.inline_frames]
            if saved_frames != current_frames:
                raise ValueError("Sampled DWARF inline identity is stale or inconsistent with re-resolution")
        matched, resolved_name, resolved_source = _match_sites(fresh.sites, function_name, source, source_span)
        from .ir_asm_analyzer import _find_llvm_tool, _sanitize_mca_insns

        tool = _find_llvm_tool("llvm-objdump")
        if not tool:
            raise ValueError("llvm-objdump is unavailable for release CFG recovery")
        text, warning = sampled._disassemble_artifact(tool, artifact, metadata, raw_bytes=True)
        if not text:
            raise ValueError(warning or "Release disassembly is unavailable")
        instructions, symbols = _decode(text, metadata)
        functions: dict[tuple[int, int, str], dict[int, float]] = {}
        for address, weight in matched.items():
            if address not in instructions or _normalized(instructions[address].text) != _normalized(sites[address]["instruction"]):
                raise ValueError("Sampled PC is not an exact release instruction boundary")
            bounds = _function_bounds(address, metadata, symbols)
            if bounds is not None:
                functions.setdefault(bounds, {})[address] = weight
        result.provenance["matched_sample_weight"] = math.fsum(matched.values())
        if not require_cycle:
            if not functions:
                raise ValueError("No sampled verified instructions within proven native function bounds")
            bounds = max(sorted(functions), key=lambda key: math.fsum(functions[key].values()))
            start, end, symbol = bounds
            body = [item for address, item in sorted(instructions.items())
                    if start <= address and address + item.size <= end]
            if not body or body[0].address != start:
                raise ValueError("Native enclosure entry is not decoded")
            if _sha256(artifact) != digest or (debug is not None and _sha256(debug) != report["debug_artifact_sha256"]):
                raise ValueError("Retained release/debug artifact changed during selection")
            result.provenance.update({
                "function_start": hex(start), "function_end": hex(end), "native_enclosing_symbol": symbol,
                "requested_function": function_name, "requested_source": str(source), "source_span": source_span,
                "resolved_function": resolved_name, "resolved_source": str(resolved_source),
                "selection_basis": "highest unique matched leaf-PC weight among verified native enclosures; address-order tie break",
                "selected_sample_weight": math.fsum(functions[bounds].values()),
                "native_enclosure_count": len(functions),
                "rankable": False,
            })
            result.available = True
            result.matched_symbol = symbol
            result.asm_lines = ["\t" + _clean(item.text) for item in body]
            result.selection_method = "sampled_native_enclosure"
            return result
        searches = []
        best = None
        for bounds, function_weights in sorted(functions.items()):
            start, end, symbol = bounds
            body = [item for address, item in sorted(instructions.items()) if start <= address < end]
            if not body or body[0].address != start:
                continue
            blocks, successors, excluded = _cfg(body)
            cycle, weight, search = _best_cycle(blocks, successors, function_weights)
            searches.append({"symbol": symbol, "function_start": hex(start), "function_end": hex(end),
                             "excluded_transfer_addresses": [hex(address) for address in excluded], **search})
            if cycle and (best is None or weight > best[0]):
                best = (weight, bounds, body, blocks, successors, cycle)
        result.provenance["searches"] = searches
        result.provenance["search_limits"] = dict(_LIMITS)
        if best is None:
            message = "No sampled verified CFG cycle within proven native function bounds and search limits"
            if any(search["search_truncated"] for search in searches):
                message += (f". The search did stop at its limits ({_LIMITS['max_cycle_instructions']} instructions or "
                            f"{_LIMITS['max_cycle_blocks']} blocks per cycle, {_LIMITS['max_search_states']:,} steps), "
                            "so a longer loop, such as an unrolled one, may exist")
            raise ValueError(message)
        weight, (start, end, symbol), body, blocks, successors, cycle = best
        chosen = [item for block in cycle for item in blocks[block]]
        cleaned = [_clean(item.text) for item in chosen]
        # Calls and counter-updating branches cannot be treated as free transfers.
        payload = []
        calls = []
        call_sites = []
        counter_branches = []
        pc_relocations = []
        for item, instruction in zip(chosen, cleaned):
            flow = _flow(instruction)
            op, _ = _split_instruction(instruction)
            if flow == "call" or op in _COUNTER_BRANCHES:
                payload.append("\t" + instruction)
                (calls if flow == "call" else counter_branches).append(hex(item.address))
                if flow == "call":
                    target = _target(instruction)
                    call_sites.append({
                        "object_address": hex(item.address),
                        "instruction": item.text,
                        "target_address": hex(target) if target is not None else None,
                        "target_symbol": symbols.get(target) if target is not None and target in instructions else None,
                    })
            elif not flow:
                if isa == "aarch64" and op in ("adr", "adrp"):
                    # Disassemblers print absolute targets. MCA assembles at a
                    # different PC: retain the original encodable displacement.
                    _, operands = _split_instruction(instruction)
                    destination, target = operands.rsplit(",", 1)
                    if re.fullmatch(r"\s*0x[0-9a-fA-F]+\s*", target):
                        base = item.address & ~0xfff if op == "adrp" else item.address
                        normalized = f"{op} {destination.strip()}, #{int(target, 16) - base}"
                        pc_relocations.append({"address": hex(item.address), "original": instruction,
                                               "mca_instruction": normalized})
                        instruction = normalized
                payload.extend(_sanitize_mca_insns([instruction]))
        if not payload:
            raise ValueError("Sampled cycle has no MCA instruction payload")
        if _sha256(artifact) != digest or (debug is not None and _sha256(debug) != report["debug_artifact_sha256"]):
            raise ValueError("Retained release/debug artifact changed during selection")
        total = report["total_sample_weight"]
        matched_weight = result.provenance["matched_sample_weight"]
        result.provenance.update({
            "function_start": hex(start), "function_end": hex(end), "native_enclosing_symbol": symbol,
            "requested_function": function_name, "requested_source": str(source), "source_span": source_span,
            "resolved_function": resolved_name, "resolved_source": str(resolved_source),
            "selected_addresses": [hex(item.address) for item in chosen],
            "cycle_block_addresses": [hex(block) for block in cycle],
            "cycle_edges": [[hex(block), hex(cycle[(index + 1) % len(cycle)])] for index, block in enumerate(cycle)],
            "sampled_pc_weights": [{"object_address": hex(item.address), "sample_weight": matched[item.address]}
                                   for item in chosen if item.address in matched],
            "selected_sample_weight": weight,
            "cycle_workload_coverage_pct": 100.0 * weight / total if total else 0.0,
            "cycle_matched_coverage_pct": 100.0 * weight / matched_weight if matched_weight else 0.0,
            "selection_basis": "highest unique matched sampled-PC weight among bounded simple CFG cycles examined; address-order tie break",
            "global_maximum_proven": False,
            "has_alternative_successors": any(len(successors[block]) > 1 for block in cycle),
            "call_addresses": calls,
            "call_sites": call_sites,
            "counter_branch_addresses": counter_branches,
            "mca_control_flow_policy": "ordinary branches omitted; calls and counter-updating branches retained and unsupported; no branch-edge frequencies inferred",
            "mca_pc_relative_relocations": pc_relocations,
            "rankable": not calls and not counter_branches,
        })
        result.available = True
        result.matched_symbol = symbol
        result.asm_lines = ["\t" + _clean(item.text) for item in body]
        result.loop_insns = payload
        result.selection_method = (
            "sampled_cfg_cycle_with_calls" if calls else
            "sampled_cfg_cycle_with_counter_branches" if counter_branches else "sampled_cfg_cycle"
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result.unavailable_reason = str(error)
    return result
