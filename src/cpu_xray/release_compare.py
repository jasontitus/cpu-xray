"""Conservative release-code diffs and separately sampled blocking helpers.

All addresses are local to a verified artifact. Cross-artifact alignment requires
an exact, unambiguous DWARF inline/source identity, never an address or a guessed
source edit mapping. Static instruction counts are not execution frequencies.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import difflib
import json
import math
from pathlib import Path
import re
from typing import Any

from . import sampled_code as sampled
from . import sampled_mca as selection
from .ir_asm_analyzer import _find_llvm_tool


_LIMITATIONS = [
    "PC weights are sampling heat, not branch/call frequencies or causal bottleneck evidence.",
    "Selected cycles are not equivalent whole-function iterations or measured execution paths.",
    "Current source/build correspondence and complete DWARF inline ancestry are unverified.",
    "Static counts are not dynamic work, latency, or total costs; no callee cost is added to parent MCA.",
    "Stack-pointer-relative memory operations are not proven spills; frame-pointer aliases are not inferred.",
    "SIMD operations are not necessarily copies. Copy-related memory transfers are only candidates; dataflow is not proven.",
    "SIMD counts denote SIMD/vector-register use, including scalar operations in those registers, not proven vectorized work.",
    "Saved native caller contexts are not revalidated here and are omitted; coverage exposes validated leaf-PC evidence only.",
]
_CATEGORIES = ("branch", "call", "stack_memory", "simd", "memory_transfer", "copy_related")


@dataclass
class _Artifact:
    profile: Path
    profile_digest: str
    region: selection.SampledRegion
    metadata: sampled._MachO
    instructions: dict[int, selection._Instruction]
    symbols: dict[int, str]
    sites: dict[int, dict[str, Any]]

    def recheck(self) -> None:
        provenance = self.region.provenance
        if selection._sha256(self.profile) != self.profile_digest:
            raise ValueError("Profile changed during release analysis")
        if selection._sha256(Path(provenance["artifact"])) != provenance["artifact_sha256"]:
            raise ValueError("Retained release artifact changed during release analysis")
        debug = provenance["debug_artifact_path"]
        if debug and selection._sha256(Path(debug)) != provenance["debug_artifact_sha256"]:
            raise ValueError("Retained DWARF artifact changed during release analysis")

    def body(self, start: int, end: int) -> list[selection._Instruction]:
        return [item for address, item in sorted(self.instructions.items()) if start <= address and address + item.size <= end]


def _load(profile_path: str | Path, function_name: str, source_path: str | Path, isa: str,
          *, require_cycle: bool = True) -> _Artifact:
    profile = Path(profile_path).expanduser().resolve()
    digest = selection._sha256(profile)
    region = selection.select_sampled_region(profile, function_name, source_path, isa,
                                             require_cycle=require_cycle)
    if not region.available:
        raise ValueError(region.unavailable_reason)
    provenance = region.provenance
    artifact = Path(provenance["artifact"])
    with artifact.open("rb") as stream:
        metadata = sampled._read_image(stream, provenance["architecture"])
    if metadata.image_uuid != provenance["image_uuid"]:
        raise ValueError("Release Mach-O identity changed after selection")
    # These ranges were freshly recovered by select_sampled_region from verified
    # DWARF, not trusted from the caller's saved JSON profile.
    bounds_provenance = provenance.get("function_bounds", {})
    metadata.function_ranges = list(bounds_provenance.get("ranges", []))
    metadata.function_bounds_provenance = bounds_provenance
    document = json.loads(profile.read_text(), object_pairs_hook=selection._unique_object,
                          parse_constant=selection._nonfinite)
    _, sites = selection._validate_sites(document["sampled_code"], metadata)
    tool = _find_llvm_tool("llvm-objdump")
    if not tool:
        raise ValueError("llvm-objdump unavailable for release analysis")
    text, warning = sampled._disassemble_artifact(tool, artifact, metadata, raw_bytes=True)
    if not text:
        raise ValueError(warning or "Release disassembly unavailable")
    instructions, symbols = selection._decode(text, metadata)
    result = _Artifact(profile, digest, region, metadata, instructions, symbols, sites)
    result.recheck()
    return result


def _frames(artifact: _Artifact, body: list[selection._Instruction]) -> dict[int, tuple[list[sampled.InlineFrame], str]]:
    tool = _find_llvm_tool("llvm-symbolizer")
    if not tool:
        return {}
    provenance = artifact.region.provenance
    result = {}
    for start in range(0, len(body), 256):
        addresses = {item.address for item in body[start:start + 256]}
        text, warning = sampled._run_tool(
            [tool, f"--obj={provenance['debug_artifact_path'] or provenance['artifact']}",
             f"--default-arch={provenance['architecture']}", "--output-style=JSON", "--inlines", "--demangle"],
            input_text="".join(f"{hex(address)}\n" for address in sorted(addresses)),
        )
        if text:
            result.update(sampled._symbolized_frames(text, addresses))
        else:
            result.update({address: ([], warning or "DWARF evidence unavailable") for address in addresses})
    return result


def _categories(text: str, isa: str, target_symbol: str | None = None) -> list[str]:
    cleaned = selection._clean(text)
    op, operands = selection._split_instruction(cleaned)
    flow = selection._flow(cleaned)
    categories = []
    if flow in ("jump", "conditional"):
        categories.append("branch")
    if flow == "call":
        categories.append("call")
    if isa == "aarch64":
        memory = bool(re.match(r"^(?:ld|st)", op) and "[" in operands)
        stack = memory and bool(re.search(r"\[\s*sp\b", operands, re.I))
        simd = bool(re.search(r"\b(?:v\d+(?:\.\w+)?|[qdsbh]\d+|z\d+(?:\.\w+)?|p\d+(?:\.\w+)?)\b", operands, re.I))
        explicit_copy = False
    else:
        explicit_copy = bool(re.fullmatch(r"movs[bwlq]", op))
        stack_transfer = bool(re.fullmatch(r"(?:push|pop)(?:[wlq]|f[wlq]?)?", op))
        memory = explicit_copy or stack_transfer or bool(re.match(r"^v?mov", op) and
                                                        ("(" in operands or "[" in operands))
        memory_operands = re.findall(r"\([^)]*\)|\[[^]]*\]", operands)
        stack = stack_transfer or bool(not op.startswith("lea") and any(
            re.search(r"\b(?:rsp|esp|sp)\b", operand, re.I) for operand in memory_operands))
        simd = bool(re.search(r"\b(?:[xyz]mm\d+|mm\d+)\b", operands, re.I))
    if stack:
        categories.append("stack_memory")
    if simd:
        categories.append("simd")
    if memory:
        categories.append("memory_transfer")
    copy_call = flow == "call" and (target_symbol or "").lstrip("_") in ("memcpy", "memmove", "bcopy")
    if memory or explicit_copy or copy_call:
        categories.append("copy_related")
    return categories


def _instruction(artifact: _Artifact, item: selection._Instruction) -> dict[str, Any]:
    text = selection._clean(item.text)
    target = selection._target(text) if selection._flow(text) in ("call", "jump", "conditional") else None
    symbol = artifact.symbols.get(target) if target in artifact.instructions else None
    return {"object_address": hex(item.address), "size": item.size, "instruction": item.text,
            "categories": _categories(item.text, artifact.region.isa, symbol)}


def _summary(instructions: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(category for item in instructions for category in item["categories"])
    return {"instruction_count": len(instructions), **{category: counts[category] for category in _CATEGORIES}}


def _coverage(artifact: _Artifact, body: list[selection._Instruction], start: int, end: int) -> dict[str, Any]:
    decoded = sum(item.size for item in body)
    return {"function_start": hex(start), "function_end": hex(end), "bounded_bytes": end - start,
            "decoded_bytes": decoded, "complete_disassembly": bool(body) and body[0].address == start
            and all(a.address + a.size == b.address for a, b in zip(body, body[1:]))
            and body[-1].address + body[-1].size == end,
            "sampled_pcs": [
                {**{key: site[key] for key in ("runtime_address", "sample_weight", "sample_pct", "instruction")},
                 "object_address": hex(address),
                 "inline_frames": [{key: frame[key] for key in ("function", "file", "line", "column")}
                                   for frame in site["inline_frames"]],
                 "context": [{key: item[key] for key in ("address", "instruction")} for item in site["context"]]}
                for address, site in sorted(artifact.sites.items()) if start <= address < end]}


def _identity(frames: list[sampled.InlineFrame], reason: str, artifact: _Artifact) -> tuple | None:
    provenance = artifact.region.provenance
    if reason or not frames or any(frame.function in ("", "??") or not Path(frame.file).is_absolute()
                                   or frame.line <= 0 or frame.column < 0 for frame in frames):
        return None
    if not any(frame.function == provenance["resolved_function"] and
               str(Path(frame.file).resolve()) == provenance["resolved_source"] for frame in frames):
        return None
    ancestry = tuple((frame.function, str(Path(frame.file).resolve())) for frame in frames)
    return ancestry, frames[0].line, frames[0].column


def _release(artifact: _Artifact) -> dict[str, Any]:
    provenance = artifact.region.provenance
    start, end = int(provenance["function_start"], 16), int(provenance["function_end"], 16)
    body = artifact.body(start, end)
    frames = _frames(artifact, body)
    regions = []
    identities = []
    evidence = []
    for item in body:
        chain, reason = frames.get(item.address, ([], "DWARF evidence unavailable"))
        identity = _identity(chain, reason, artifact)
        full_identity = tuple((frame.function, frame.file, frame.line, frame.column) for frame in chain)
        record = {**_instruction(artifact, item), "inline_frames": [asdict(frame) for frame in chain],
                  "source_status": reason, "alignment_eligible": identity is not None}
        evidence.append(record)
        # Unknown instructions stay separate; never infer the preceding source line.
        if (not regions or identity is None or full_identity != identities[-1] or
                body[len(evidence) - 2].address + body[len(evidence) - 2].size != item.address):
            regions.append({"region_index": len(regions), "identity": identity, "instruction_indexes": []})
            identities.append(full_identity)
        regions[-1]["instruction_indexes"].append(len(evidence) - 1)
    return {"provenance": provenance, "coverage": _coverage(artifact, body, start, end),
            "instructions": evidence, "regions": regions, "static_summary": _summary(evidence)}


def _canonical(artifact: _Artifact, release: dict[str, Any]) -> list[str]:
    # Labels use verified identity plus position *within* that region, not an
    # address shared across artifacts. Repeated identities cannot name a target.
    counts = Counter(region["identity"] for region in release["regions"] if region["identity"] is not None)
    labels = {}
    start = int(release["coverage"]["function_start"], 16)
    end = int(release["coverage"]["function_end"], 16)
    # Concrete DWARF ranges may cover only part of the executable. An unbounded
    # same-named symbol still makes an otherwise bounded call target ambiguous.
    native_names = Counter(name for address, name in artifact.symbols.items()
                           if address in artifact.instructions)
    for region in release["regions"]:
        identity = region["identity"]
        if identity is not None and counts[identity] == 1:
            for ordinal, index in enumerate(region["instruction_indexes"]):
                labels[int(release["instructions"][index]["object_address"], 16)] = repr((identity, ordinal))
    result = []
    for record in release["instructions"]:
        text = selection._normalized(selection._clean(record["instruction"]))
        flow = selection._flow(text)
        target = selection._target(text) if flow in ("call", "jump", "conditional") else None
        if flow in ("call", "jump", "conditional") and target is None:
            record["target_comparison_available"] = False
        if target is not None:
            label = labels.get(target)
            bounds = selection._function_bounds(target, artifact.metadata, artifact.symbols)
            if (label is None and not start <= target < end and bounds is not None and
                    bounds[0] == target and target in artifact.instructions and native_names[bounds[2]] == 1):
                label = "native-entry:" + bounds[2]
            record["target_comparison_available"] = label is not None
            if label is None:
                label = "unresolved-target"
            text = re.sub(r"(?:0x)?[0-9a-fA-F]+$", lambda _: "<" + label + ">", text)
        record["comparison_text"] = text
        result.append(text)
    return result


def compare_release_profiles(baseline_profile: str | Path, candidate_profile: str | Path,
                             function_name: str, source_path: str | Path, isa: str) -> dict:
    """Compare independently verified enclosing functions, retaining unmatched code."""
    result: dict[str, Any] = {
        "available": False, "unavailable_reason": "", "mode": "release_compare", "isa": isa,
        "alignment_basis": "exact supplied function/file inline ancestry and innermost source line/column",
        "outer_callsite_equivalence": "not asserted; outer source coordinates are retained but not cross-artifact anchors",
        "requested_function": function_name, "limitations": list(_LIMITATIONS) + [
            "Alignment requires identical supplied DWARF function/file ancestry and innermost line/column, occurring in one contiguous full-frame region per artifact. Changed innermost lines and repeated identities remain unmatched; outer callsite line/column equivalence is not asserted.",
            "Instruction diffs are textual within aligned regions, not proof of semantic equivalence. Non-control address operands are not relocation-normalized; literal changes may be relocation only.",
            "Unique exact native entry symbols normalize external direct targets; equal names do not prove equal callee implementations.",
            "Unresolved control-flow target identities, including indirect targets, are unavailable even when instruction text matches; raw target addresses are never cross-artifact identities.",
        ],
        "register_dependencies": {"available": False, "reason": "No verified ISA operand read/write, alias, implicit-register or flag model; dependency changes are not inferred from text."},
    }
    try:
        baseline = _load(baseline_profile, function_name, source_path, isa)
        candidate = _load(candidate_profile, function_name, source_path, isa)
        if (baseline.region.provenance["resolved_function"], baseline.region.provenance["resolved_source"]) != (
                candidate.region.provenance["resolved_function"], candidate.region.provenance["resolved_source"]):
            raise ValueError("Profiles do not resolve to the same exact requested function/source identity")
        left, right = _release(baseline), _release(candidate)
        left_text, right_text = _canonical(baseline, left), _canonical(candidate, right)
        groups = []
        for release in (left, right):
            grouped: dict[tuple, list[dict[str, Any]]] = {}
            for region in release["regions"]:
                if region["identity"] is not None:
                    grouped.setdefault(region["identity"], []).append(region)
            groups.append(grouped)
        alignments = []
        matched = [set(), set()]
        readable = []
        comparison_warnings = []
        diff_lines = 0
        for identity, regions in groups[0].items():
            others = groups[1].get(identity, [])
            if len(regions) != 1 or len(others) != 1:
                continue
            a, b = regions[0], others[0]
            matched[0].add(a["region_index"])
            matched[1].add(b["region_index"])
            ai, bi = a["instruction_indexes"], b["instruction_indexes"]
            at, bt = [left_text[index] for index in ai], [right_text[index] for index in bi]
            changes = [{"operation": tag, "baseline_instruction_indexes": ai[i:j],
                        "candidate_instruction_indexes": bi[k:l]}
                       for tag, i, j, k, l in difflib.SequenceMatcher(a=at, b=bt).get_opcodes()]
            for change in changes:
                unknown = any(release["instructions"][index].get("target_comparison_available") is False
                              for release, indexes in ((left, change["baseline_instruction_indexes"]),
                                                       (right, change["candidate_instruction_indexes"]))
                              for index in indexes)
                change["target_identity_comparable"] = not unknown
                if unknown and change["operation"] == "equal":
                    change["operation"] = "unavailable_target_identity"
            before = _summary([left["instructions"][index] for index in ai])
            after = _summary([right["instructions"][index] for index in bi])
            alignments.append({"identity": identity, "baseline_region": a["region_index"],
                               "candidate_region": b["region_index"], "instruction_diff": changes,
                               "static_count_changes": {key: after[key] - before[key] for key in before}})
            for change in changes:
                if change["operation"] == "equal":
                    continue
                if change["operation"] == "unavailable_target_identity":
                    comparison_warnings.append(
                        f"Region {a['region_index']}/{b['region_index']}: matching normalized "
                        "instruction text has unavailable control-flow target identity; "
                        "neither a code change nor target equivalence is established."
                    )
                    continue
                for prefix, release, indexes in (("-", left, change["baseline_instruction_indexes"]),
                                                 ("+", right, change["candidate_instruction_indexes"])):
                    for index in indexes:
                        diff_lines += 1
                        if len(readable) < 200:
                            item = release["instructions"][index]
                            readable.append(f"{prefix} region {a['region_index']}/{b['region_index']} {item['object_address']}: {item['instruction']}"[:240])
        for side, release in enumerate((left, right)):
            release["unmatched_regions"] = [region["region_index"] for region in release["regions"]
                                            if region["region_index"] not in matched[side]]
            indexes = {index for region in release["regions"] if region["region_index"] in matched[side]
                       for index in region["instruction_indexes"]}
            addresses = {release["instructions"][index]["object_address"] for index in indexes}
            weight = math.fsum(site["sample_weight"] for site in release["coverage"]["sampled_pcs"]
                               if site["object_address"] in addresses)
            total = release["provenance"]["total_sample_weight"]
            release["alignment_coverage"] = {"matched_instructions": len(indexes), "total_instructions": len(release["instructions"]),
                                             "matched_sample_weight": weight,
                                             "workload_sample_pct": 100 * weight / total if total else 0.0}
        baseline.recheck()
        candidate.recheck()
        result.update({"available": bool(alignments), "baseline": left, "candidate": right,
                       "aligned_regions": alignments, "readable_diff": readable,
                       "comparison_warnings": comparison_warnings,
                       "readable_diff_truncated": diff_lines > len(readable),
                       "readable_diff_total_lines": diff_lines})
        if not alignments:
            result["unavailable_reason"] = "No comparable unambiguous verified DWARF region identity; all code retained as unmatched"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result["unavailable_reason"] = str(error)
    return result


def _call(artifact: _Artifact, item: selection._Instruction) -> dict[str, Any]:
    target = selection._target(selection._clean(item.text))
    bounds = selection._function_bounds(target, artifact.metadata, artifact.symbols) if target is not None else None
    exact = bounds is not None and bounds[0] == target and target in artifact.instructions
    return {"object_address": hex(item.address), "instruction": item.text,
            "target_address": hex(target) if target is not None else None,
            "target_symbol": bounds[2] if exact else None, "available": exact,
            "unavailable_reason": "" if exact else "Indirect, interior, undecoded, or missing exact native function bounds"}


def analyze_blocking_helpers(profile_path: str | Path, function_name: str,
                             source_path: str | Path, isa: str) -> dict:
    """Inspect distinct exact direct callees of the selected cycle, without recursion."""
    result: dict[str, Any] = {
        "available": False, "unavailable_reason": "", "mode": "blocking_helpers", "isa": isa,
        "requested_function": function_name, "helpers": [], "unavailable_calls": [],
        "limitations": list(_LIMITATIONS) + [
            "Helper samples are their own leaf PCs within proven bounds, never inherited caller heat; absence of samples does not prove absence of work.",
            "Nested calls are listed only, not recursively expanded or costed. Shared-helper samples cannot be attributed to one caller.",
            "Native function bounds may include padding; decoded byte coverage is reported, and undecoded bytes are not filled in.",
        ],
    }
    try:
        artifact = _load(profile_path, function_name, source_path, isa)
        provenance = artifact.region.provenance
        calls = [_call(artifact, artifact.instructions[int(address, 16)]) for address in provenance["call_addresses"]]
        grouped: dict[int, list[dict[str, Any]]] = {}
        unavailable = []
        for call in calls:
            if call["available"]:
                grouped.setdefault(int(call["target_address"], 16), []).append(call)
            else:
                unavailable.append(call)
        helpers = []
        for target, call_sites in grouped.items():
            start, end, symbol = selection._function_bounds(target, artifact.metadata, artifact.symbols)
            body = artifact.body(start, end)
            instructions = [_instruction(artifact, item) for item in body]
            coverage = _coverage(artifact, body, start, end)
            own_weight = math.fsum(site["sample_weight"] for site in coverage["sampled_pcs"])
            mapped_weight = math.fsum(site["sample_weight"] for site in coverage["sampled_pcs"] if site["instruction"] is not None)
            total = provenance["total_sample_weight"]
            nested = [_call(artifact, item) for item in body if selection._flow(selection._clean(item.text)) == "call"]
            for call in nested:
                call["recursive_self_call"] = call["target_address"] == hex(start)
                call["expanded"] = False
            helpers.append({"available": True, "target_address": hex(start), "target_symbol": symbol,
                            "call_sites": call_sites, "instructions": instructions, "static_summary": _summary(instructions),
                            "coverage": coverage, "own_sample_weight": own_weight, "own_mapped_sample_weight": mapped_weight,
                            "own_workload_sample_pct": 100 * own_weight / total if total else 0.0,
                            "own_samples_present": bool(coverage["sampled_pcs"]), "nested_calls": nested})
        artifact.recheck()
        result.update({"available": True, "provenance": provenance, "call_sites": calls,
                       "helpers": helpers, "unavailable_calls": unavailable, "recursion_depth": 0})
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result["unavailable_reason"] = str(error)
    return result
