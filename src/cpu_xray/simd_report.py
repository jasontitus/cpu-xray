"""SIMD instruction mix and leaf-PC heat from a verified release artifact."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

from .cpu_profiles import CPUProfile
from .simd import classify_instruction, lookup_categories, recommend_simd, summarize_instructions


_LIMITATIONS = [
    "Static counts cover the selected native enclosure, not exclusively the requested inline symbol; other enclosures are not aggregated.",
    "Leaf-PC weights are sampling heat, not dynamic instruction counts, lane utilization, stalls, or causal bottleneck evidence.",
    "Percentages retain the original whole-workload denominator, including unmapped and out-of-enclosure samples.",
    "Current source/build correspondence and complete DWARF inline ancestry are unverified; caller contexts are not added to leaf heat.",
    "CPU profiles are static models, not proof of host extensions or executable compatibility; no local SIMD timing is performed.",
    "Missing samples do not prove cold code; recommendations use only positively sampled decoded instructions.",
    "Table-lookup categories found in the contiguous enclosure attach to the first sampled PC at or up to two "
    "instructions after the lookup (timer-sample skid); they are pattern matches, not dataflow proofs.",
]
_KINDS = ("vector", "scalar_fp", "mask", "transfer", "scalar", "unknown")


def analyze_simd_profile(profile_path: str | Path, function_name: str,
                         source_path: str | Path, cpu: CPUProfile) -> dict:
    """Revalidate release identity and describe the selected native enclosure."""
    # Release loading imports analyzer helpers; keep that dependency lazy.
    from . import release_compare as release

    result: dict[str, Any] = {
        "available": False, "unavailable_reason": "", "mode": "sampled_simd",
        "provenance": {}, "static_summary": {}, "sampled_summary": {},
        "hot_instructions": [], "recommendations": [], "limitations": list(_LIMITATIONS),
    }
    try:
        if cpu.isa not in ("aarch64", "x86_64"):
            raise ValueError("SIMD analysis supports only aarch64 and x86_64")
        artifact = release._load(profile_path, function_name, source_path, cpu.isa, require_cycle=False)
        provenance = artifact.region.provenance
        start = int(provenance["function_start"], 16)
        end = int(provenance["function_end"], 16)
        body = artifact.body(start, end)
        if not body:
            raise ValueError("No decoded instructions in verified native enclosure")
        frames = release._frames(artifact, body)
        static = summarize_instructions((item.text for item in body), cpu.isa)
        static["scope"] = "native_enclosure_not_exclusive_inline_symbol"
        static["decoded_bytes"] = sum(item.size for item in body)
        static["bounded_bytes"] = end - start
        static["complete_disassembly"] = (
            body[0].address == start and body[-1].address + body[-1].size == end
            and all(a.address + a.size == b.address for a, b in zip(body, body[1:])))
        total = provenance["total_sample_weight"]
        weights: dict[str, list[float]] = {kind: [] for kind in _KINDS}
        family_weights: dict[str, list[float]] = {}
        width_weights: dict[str, list[float]] = {}
        category_weights: dict[str, list[float]] = {}
        scalable_weights = []
        hot = []
        texts = []
        extra_categories: list[list[str]] = []
        decoded_addresses = {item.address for item in body}
        # Def-use look-back needs the contiguous body, not the gappy sampled PCs.
        # Timer samples skid past long-latency loads onto the next instructions,
        # so a lookup's categories attach to the first sampled PC at or within
        # two instructions after it.
        lookups: dict[int, list[str]] = {}
        for position, categories in lookup_categories([item.text for item in body], cpu.isa).items():
            for candidate in body[position:position + 3]:
                site = artifact.sites.get(candidate.address)
                if site is not None and site["sample_weight"] > 0:
                    merged = lookups.setdefault(candidate.address, [])
                    merged.extend(category for category in categories if category not in merged)
                    break
        for item in body:
            site = artifact.sites.get(item.address)
            if site is None or site["sample_weight"] <= 0:
                continue
            weight = site["sample_weight"]
            classification = classify_instruction(item.text, cpu.isa)
            extra = lookups.get(item.address, [])
            classification["categories"] = classification["categories"] + extra
            extra_categories.append(extra)
            weights[classification["kind"]].append(weight)
            if classification["family"]:
                family_weights.setdefault(classification["family"], []).append(weight)
            if classification["width_bits"] is not None:
                width_weights.setdefault(str(classification["width_bits"]), []).append(weight)
            if classification["scalable"]:
                scalable_weights.append(weight)
            for category in classification["categories"]:
                category_weights.setdefault(category, []).append(weight)
            chain, reason = frames.get(item.address, ([], "DWARF evidence unavailable"))
            known_source = bool(chain and chain[0].file not in ("", "??") and chain[0].line > 0)
            hot.append({"object_address": hex(item.address), "instruction": item.text,
                        "sample_weight": weight, "workload_sample_pct": 100 * weight / total if total else 0.0,
                        "classification": classification, "inline_frames": [asdict(frame) for frame in chain],
                        "source_status": reason or ("available" if known_source else "DWARF source unavailable")})
            texts.append(item.text)
        unmapped = math.fsum(site["sample_weight"] for address, site in artifact.sites.items()
                             if start <= address < end and address not in decoded_addresses)
        weights["unknown"].append(unmapped)
        kind_weights = {kind: math.fsum(values) for kind, values in weights.items()}
        own_weight = math.fsum(kind_weights.values())
        mapped_weight = math.fsum(item["sample_weight"] for item in hot)
        sampled_summary = summarize_instructions(texts, cpu.isa, extra_categories=extra_categories)
        sampled_summary.update({
            "scope": "unique_positively_sampled_decoded_leaf_pcs_in_native_enclosure",
            "instruction_count_meaning": "unique decoded sampled PCs, not dynamic executions",
            "total_sample_weight": total, "own_sample_weight": own_weight,
            "mapped_sample_weight": mapped_weight, "unmapped_sample_weight": unmapped,
            "outside_enclosure_or_unrepresented_sample_weight": max(0.0, total - own_weight),
            "workload_sample_pct": 100 * own_weight / total if total else 0.0,
            "kind_sample_weights": kind_weights,
            "kind_workload_sample_pct": {kind: 100 * weight / total if total else 0.0
                                         for kind, weight in kind_weights.items()},
            "family_sample_weights": {key: math.fsum(values) for key, values in family_weights.items()},
            "width_sample_weights": {key: math.fsum(values) for key, values in width_weights.items()},
            "category_sample_weights": {key: math.fsum(values) for key, values in category_weights.items()},
            "scalable_sample_weight": math.fsum(scalable_weights),
        })
        recommendations = recommend_simd(sampled_summary, cpu, "sampled") if texts else []
        for recommendation in recommendations:
            recommendation["evidence_kind"] = "sampled"
            recommendation["scope"] = "positively_sampled_decoded_leaf_pcs_in_native_enclosure"
            evidence = recommendation["evidence"]
            cited_weights = {category: sampled_summary["category_sample_weights"][category]
                             for category in evidence.get("category_counts", {})}
            evidence.update({
                "sample_weight_by_category": cited_weights,
                "total_sample_weight": total,
                "workload_sample_pct_by_category": {
                    category: 100 * weight / total if total else 0.0
                    for category, weight in cited_weights.items()},
                "sample_weight_interpretation": (
                    "Categories overlap and must not be summed. Weights are leaf-PC sampling heat, "
                    "not causal bottleneck evidence, dynamic instruction counts, or lane utilization."),
            })
        artifact.recheck()
        result.update({"available": True, "provenance": {**provenance, "cpu_id": cpu.cpu_id,
                       "simd_scope": "native_enclosure_not_exclusive_inline_symbol"},
                       "static_summary": static, "sampled_summary": sampled_summary,
                       "hot_instructions": sorted(hot, key=lambda item: (-item["sample_weight"], int(item["object_address"], 16))),
                       "recommendations": recommendations,
                       "limitations": list(dict.fromkeys(_LIMITATIONS + static["limitations"]))})
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        result["unavailable_reason"] = str(error)
    return result
