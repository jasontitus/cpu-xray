"""Conditional SIMD experiments joining independently revalidated release reports.

Workload domains are caller attestations, never verified runtime correspondence.
JSON input is rescanned by :mod:`workload`; string sizes are encoded payload sizes.
Telemetry accepts exactly workload.import_telemetry's generic version-1 schema,
without requiring any counter names. Arbitrary names/units do not establish
per-call lengths or domain semantics: telemetry is retained for inspection but
cannot automatically enable these distribution-driven experiments. No additional
named telemetry schema is interpreted here.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from . import dependencies, simd_report, workload
from .cpu_profiles import CPUProfile
from .simd import classify_instruction


_LIMITATIONS = [
    "All recommendations are conditional experiments, not measured gains or proof of vectorizability.",
    "Workload association with the target is caller-attested, not verified runtime correspondence.",
    "Lexical bytes, string lengths, and structural counts do not establish independent operations or runtime call sizes.",
    "PC heat is not dynamic instruction counts, branch-edge frequency, lane utilization, or causal stalls.",
    "Absence of register RAW edges does not prove independence; memory aliasing and source semantics remain unproven.",
    "Selected cycles are bounded CFG candidates, not proven executed paths; cold enclosure counts are not hot-loop evidence.",
    "Dependency support remains the existing decoder's bounded subset; EVEX/SVE and unsupported semantics provide no proof.",
    "CPU models do not verify executable compatibility or hardware/OS dispatch support.",
]
_IDENTITY_FIELDS = (
    "profile_path", "artifact", "artifact_sha256", "image_uuid", "architecture",
    "runtime_load_address", "debug_artifact_path", "debug_artifact_sha256",
    "requested_function", "requested_source", "resolved_function", "resolved_source",
    "native_enclosing_symbol", "function_start", "function_end", "total_sample_weight",
)


def _digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid sample weight in joined release evidence")
    return value


def _join(simd: dict, dep: dict, isa: str) -> tuple[list[dict], list[dict]]:
    """Intersect selected target PCs, not all heat in the native enclosure."""
    left, right = simd["provenance"], dep["provenance"]
    for field in _IDENTITY_FIELDS:
        if field not in left or field not in right or left[field] != right[field]:
            raise ValueError(f"Release report provenance mismatch: {field}")
    for provenance in (left, right):
        if provenance.get("evidence_kind") != "retained_release_sampled_instructions":
            raise ValueError("Release report lacks verified instruction provenance")
    architecture_isa = {"arm64": "aarch64", "arm64e": "aarch64", "x86_64": "x86_64", "x86_64h": "x86_64"}
    if dep.get("isa") != isa or architecture_isa.get(left["architecture"]) != isa:
        raise ValueError("Release report ISA mismatch")
    if simd.get("mode") != "sampled_simd" or dep.get("mode") != "release_dependencies":
        raise ValueError("Release report mode mismatch")
    if left.get("simd_scope") != "native_enclosure_not_exclusive_inline_symbol":
        raise ValueError("SIMD report native scope is unverified")
    if dep.get("decoder", {}).get("bytes_source") != "retained release executable":
        raise ValueError("Dependency decoder lacks retained release bytes")
    addresses = right["selected_addresses"]
    records = dep["instructions"]
    if not addresses or len(set(addresses)) != len(addresses) or addresses != [item["address"] for item in records]:
        raise ValueError("Dependency selected addresses disagree with decoded instructions")
    start, end = int(left["function_start"], 16), int(left["function_end"], 16)
    if any(not start <= int(item["address"], 16) < int(item["address"], 16) + item["size"] <= end for item in records):
        raise ValueError("Dependency selected addresses escape the verified native scope")
    selected = set(addresses)
    hot_by_address = {item["object_address"]: item for item in simd["hot_instructions"]}
    if len(hot_by_address) != len(simd["hot_instructions"]):
        raise ValueError("Duplicate SIMD sampled addresses")
    classifications = {item["address"]: classify_instruction(item["instruction"], isa) for item in records}
    hot = []
    seen = set()
    for site in right["sampled_pc_weights"]:
        address, weight = site["object_address"], _weight(site["sample_weight"])
        if address in seen or address not in selected:
            raise ValueError("Sampled address does not uniquely belong to the selected cycle")
        seen.add(address)
        if not weight:
            continue
        match = hot_by_address.get(address)
        if match is None or _weight(match["sample_weight"]) != weight:
            raise ValueError("Selected sample weight/address does not match SIMD leaf heat")
        # Capstone and LLVM may print different operand dialects. Compare their
        # conservative classifications rather than requiring textual equality.
        classification = classifications[address]
        if any(classification[key] != match["classification"][key]
               for key in ("kind", "width_bits", "scalable", "categories")):
            raise ValueError("Decoder and SIMD classification disagree at a selected sampled PC")
        hot.append(match)
    total = _weight(right["total_sample_weight"])
    selected_weight = math.fsum(item["sample_weight"] for item in hot)
    if selected_weight != _weight(right["selected_sample_weight"]) or selected_weight > total:
        raise ValueError("Selected sample weights disagree with the release denominator")
    for edge in dep["dependencies"]:
        if edge["producer_address"] not in selected or edge["consumer_address"] not in selected:
            raise ValueError("Dependency edge escapes selected addresses")
    if dep["loop_carried_dependencies"] != [edge for edge in dep["dependencies"] if edge["iteration_distance"] == 1]:
        raise ValueError("Loop-carried dependency evidence disagrees with RAW edges")
    return hot, list(classifications.values())


def _distribution(report: dict, domain: str) -> dict:
    if report["mode"] != "workload_lexical":
        return {"supports_batching": False, "short_strings": 0,
                "reason": "Generic telemetry names/units do not establish domain-specific length or work distributions."}
    metrics = {"evidence_kind": report["evidence_kind"], "bytes": report["bytes"],
               "domain": domain, "supports_batching": False, "short_strings": 0}
    if domain == "bytes":
        metrics.update({"minimum_experiment_batch_bytes": 16,
                        "supports_batching": report["bytes"] >= 16,
                        "scope": "one_file_not_runtime_call_lengths"})
    elif domain == "json-strings":
        strings = report["strings"]
        short = long = 0
        for bucket, count in strings["length_histogram_bytes"].items():
            lower, upper = (0, 0) if bucket == "0" else tuple(map(int, bucket.split("-")))
            short += count if upper < 16 else 0
            long += count if lower >= 16 else 0
        metrics.update({"strings": strings, "short_strings": short, "strings_at_least_16_bytes": long,
                        "supports_batching": strings["completed_payload_bytes"] >= 16 and (long > 0 or strings["completed"] >= 2)})
    else:
        histogram = report["blocks"]["structural_popcount_histogram"]
        multiple = sum(count for value, count in histogram.items() if int(value) >= 2)
        metrics.update({"structural_bytes": report["structural_bytes"], "blocks": report["blocks"],
                        "structural_definition": report["structural_definition"],
                        "blocks_with_multiple_structurals": multiple, "supports_batching": multiple > 0})
    return metrics


def _validation(isa: str) -> dict:
    dispatch = ("Use runtime dispatch with exact extension checks, CPUID plus XGETBV/OS-enabled state for AVX-family paths; retain a compatible scalar fallback."
                if isa == "x86_64" else
                "Use runtime dispatch with platform ARM feature and OS-state checks for the exact extensions; retain a compatible baseline/NEON or scalar fallback. Do not infer SVE support.")
    return {
        "correctness": "Compare against the frozen reference on representative and adversarial inputs; preserve ordering, aliasing, overflow, FP rounding/NaNs, JSON escapes/UTF-8 and error behavior as applicable.",
        "tails": "Exercise empty, 1-byte, vector-width-minus/plus-one, exact-width, odd-length, unaligned and page-boundary inputs; prove bounds and no overread/overwrite, including short-string tails.",
        "dispatch": dispatch,
        "codegen": "Rebuild and reprofile the candidate independently; verify the intended release instruction change and do not reuse baseline PCs.",
        "ABBA": "Freeze baseline; preregister a gain threshold and nonregression floor. Compare equal input bytes and operation counts with palindromic ABBA on compatible hardware, quiet host and A/A controls. Accept only passing correctness and hardware-counter/residency gates; wall-only results are not hardware verification.",
        "falsification": "Reject if the intended instruction/work reduction is absent, correctness fails, or fixed-work ABBA misses the preregistered gain/nonregression criteria, including short and tail cases.",
    }


def review_simd(profile_path: str | Path, function_name: str, source_path: str | Path,
                cpu: CPUProfile, *, workload_path: str | Path, workload_format: str = "json",
                workload_domain: str = "bytes") -> dict:
    """Review verified sampled loops against caller-associated raw workload data."""
    result = {"available": False, "unavailable_reason": "", "mode": "simd_review",
              "provenance": {"workload_association": "caller_attested_not_runtime_verified",
                             "workload_domain": workload_domain, "workload_format": workload_format},
              "recommendations": [], "blockers": [], "limitations": list(_LIMITATIONS),
              "simd_report": {}, "dependency_report": {}, "workload_report": {}}
    try:
        if workload_domain not in ("bytes", "json-strings", "json-structurals"):
            raise ValueError("workload_domain must be bytes, json-strings, or json-structurals")
        if workload_format not in ("json", "telemetry"):
            raise ValueError("workload_format must be json or telemetry")
        before = _digest(profile_path)
        simd = simd_report.analyze_simd_profile(profile_path, function_name, source_path, cpu)
        result["simd_report"] = simd
        dep = dependencies.analyze_dependencies(profile_path, function_name, source_path, cpu.isa)
        result["dependency_report"] = dep
        distribution = (workload.analyze_workload(workload_path) if workload_format == "json"
                        else workload.import_telemetry(workload_path))
        result["workload_report"] = distribution
        result["limitations"].extend(distribution.get("limitations", []))
        if _digest(profile_path) != before:
            raise ValueError("Profile changed between SIMD and dependency review")
        result["provenance"].update({"profile_sha256": before, "workload": distribution["provenance"]})
        for name, report in (("SIMD", simd), ("Dependency", dep)):
            if not report["available"]:
                result["blockers"].append(f"{name} evidence unavailable: {report['unavailable_reason']}; no joined proof.")
        if result["blockers"]:
            result["unavailable_reason"] = "; ".join(result["blockers"])
            return result
        hot, classes = _join(simd, dep, cpu.isa)
        result["provenance"].update({"release": dep["provenance"], "join_status": "matching_verified_release_scope_and_selected_pcs"})
        metrics = _distribution(distribution, workload_domain)
        result["workload_metrics"] = metrics
        result["available"] = True
        if not hot:
            result["blockers"].append("No positively sampled decoded target PCs on the selected cycle; enclosure counts and unmapped heat cannot enable candidates.")
            return result
        if any(item["scalable"] for item in classes):
            result["blockers"].append("Scalable selected instructions remain outside the supported dependency review.")
            return result
        unclassified_addresses = [record["address"] for record, classification in zip(dep["instructions"], classes)
                                  if classification["kind"] == "unknown"]
        if unclassified_addresses:
            result["blockers"].append("Unknown SIMD classification on decoder-supported selected instructions blocks scalar-loop promotion; only classified sampled operations can support vector experiments.")
        if distribution["mode"] != "workload_lexical":
            result["blockers"].append(metrics["reason"])
            return result
        if not metrics["supports_batching"] and not metrics["short_strings"]:
            result["blockers"].append("Workload distribution supplies insufficient nonempty domain work for a batching or short-string experiment.")
            return result
        caveats = {"loop_carried_dependencies": dep["loop_carried_dependencies"],
                   "unresolved_reads": dep["unresolved_reads"], "unproven_effects": dep["unproven_effects"],
                   "chain_confidence": dep["chain_confidence"], "memory_dependencies": dep["memory_dependencies"],
                   "limitations": dep["limitations"], "independence_proven": False,
                   "unclassified_selected_addresses": unclassified_addresses}

        def add(identifier: str, hypothesis: str, sites: list[dict], conditions: list[str]) -> None:
            result["recommendations"].append({
                "id": identifier, "family": "simd", "hypothesis": hypothesis,
                "conditions": conditions, "evidence": {
                    "kind": "verified_sampled_release_and_caller_associated_workload",
                    "scope": "positively_sampled_target_pcs_on_selected_cfg_cycle",
                    "release_sites": [{key: site[key] for key in ("object_address", "instruction", "sample_weight", "workload_sample_pct", "classification")} for site in sites],
                    "total_sample_weight": dep["provenance"]["total_sample_weight"],
                    "workload_metrics": metrics, "dependency_caveats": caveats,
                    "workload_association": "caller_attested_not_runtime_verified"},
                "validation": _validation(cpu.isa)})

        vectorized = any(item["kind"] in ("vector", "mask", "transfer") for item in classes)
        if metrics["supports_batching"] and not vectorized and not unclassified_addresses and any(site["classification"]["kind"] == "scalar" for site in hot):
            add("simd_scalar_batching", "If source and runtime distributions confirm enough independent domain work, batch this sampled scalar cycle into SIMD chunks; predict fewer scalar operations per unit work and a fixed-work ABBA gain.",
                [site for site in hot if site["classification"]["kind"] == "scalar"],
                ["Establish that this scalar loop actually processes the caller-attested domain, not only loop control or unrelated arithmetic.",
                 "Prove memory safety, aliasing and per-element semantics independently; missing RAW edges are not independence evidence.",
                 "Inspect every loop-carried RAW edge, separating induction/control from true value recurrences; preserve recurrences or prove a legal scan/reduction/batching transformation.",
                 "Confirm enough work per invocation to amortize setup; file size or multiple strings do not prove independent runtime work."])
        vector_hot = [site for site in hot if site["classification"]["kind"] == "vector"]
        if workload_domain == "json-strings" and metrics["short_strings"] and vector_hot:
            add("simd_short_string_narrow", "If the sampled vector path handles the observed short encoded JSON strings, compare a narrower or simpler SIMD fast path with the current path; predict less setup/shuffle/tail work and a fixed-work ABBA gain without long-string regressions.", vector_hot,
                ["Verify actual decoded/call lengths and that these strings reach this path; lexical lengths are encoded payload sizes.",
                 "Use a measured length threshold; on fixed-width NEON test simpler operations rather than assuming a narrower ISA exists.",
                 "Preserve escapes, UTF-8, validation/error behavior and bounds without reading a full vector beyond available input."])
        edges = dep["dependencies"]
        for identifier, categories, hypothesis in (
            ("simd_vector_domain_shuffle", {"shuffle", "mask_extract", "register_extract"},
             "If source semantics permit retaining values/predicates in the vector domain, replace the cited shuffle/extraction chain; predict fewer transfers/shuffles per unit work and a fixed-work ABBA gain."),
            ("simd_vector_reduction", {"reduction"},
             "If the cited reduction chain can legally use independent accumulators or delayed horizontal reduction, compare that variant; predict reduced serial reduction work and a fixed-work ABBA gain."),
        ):
            sites = [site for site in hot if categories.intersection(site["classification"]["categories"])
                     and any(site["object_address"] in (edge["producer_address"], edge["consumer_address"]) for edge in edges)]
            if sites and metrics["supports_batching"]:
                add(identifier, hypothesis, sites,
                    ["Inspect cited RAW consumers and loop-carried edges; edges are register relationships, not measured latency or a causal bottleneck.",
                     "Prove lane order, mask meaning and reduction/FP/overflow semantics; compare against competing memory/setup explanations."])
        if not result["recommendations"]:
            result["blockers"].append("No eligible conditional experiment: selected cycle is already vectorized, lacks relevant positively sampled operations/RAW links, or lacks domain-specific workload support.")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result["available"] = False
        result["recommendations"] = []
        result["unavailable_reason"] = str(error)
        result["blockers"].append(str(error))
    return result
