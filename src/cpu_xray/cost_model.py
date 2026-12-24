"""5-Regime CPU Microarchitectural Cost Model & Two-Phase LLM Synthesis Dossier Generator (`cost_model.py`).

Inspired by `metal-xray/cost_model.py`, adapted for out-of-order superscalar CPUs:
  - Hypothesizes Working-Set Cache Capacity (`L1D_RESIDENT`, `L2_RESIDENT`, `L3_OR_SLC_RESIDENT`, `DRAM_SPILL`)
    across heterogeneous targets (e.g. `Apple M2 Max` 128 KiB L1D / 16 MiB L2 vs. `Intel Kaby Lake` 32 KiB L1D / 256 KiB L2).
  - Classifies code into 5 static CPU bottleneck hypotheses (not measured regimes):
      1. `SERIAL_DEPENDENCY_LATENCY_BOUND` (pointer/index chase, serial input-cursor chain, `llvm-mca` stall ratio >= 1.65x)
      2. `CACHE_OR_DRAM_LATENCY_BOUND` (random/hash-table probes spilling L1D into L2/L3/SLC/DRAM)
      3. `BRANCH_MISPREDICT_OR_BOUNDS_BOUND` (high static branch density or `panic_bounds_check` inside loops)
      4. `SCALAR_PORT_OR_MISSED_SIMD_BOUND` (unvectorized scalar loop without loop-carried pointer dependency)
      5. `SIMD_OR_MEMORY_BANDWIDTH_BOUND` (vectorized NEON/AVX2 streaming/tiled kernel; optimize fusion/spills/tails)
  - Provides Two-Phase LLM Prompting:
      * Turn 1 (`render_turn1_guardrails`): ~115-token correctness + cache/SIMD guardrail + parametric `const`/`#ifndef` hook.
      * Turn 2 (`render_compact_turn2_digest`): ~230-token surgical post-attempt forensics (diff-fuzz + ABBA PMU counters + IR/MCA).
      * Full (`render_synthesis_dossier`): Multi-CPU forensic breakdown + optional extracted code chunk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .cpu_profiles import CPUProfile, render_cpu_idiom_sheet, resolve_cpu_profile
from .c_context import CPreprocessingError
from .hotspot import ExtractedChunk, extract_optimization_chunk
from .ir_asm_analyzer import StaticCodeProfile, analyze_source_function


@dataclass
class CPUCostEstimate:
    cpu_id: str
    cpu_display_name: str
    function_name: str
    working_set_kb: float | None
    cache_residency_tier: str           # "L1D_RESIDENT", "L2_RESIDENT", "L3_OR_SLC_RESIDENT", "DRAM_SPILL"
    modeled_random_load_cycles: float | None
    est_cycles_per_iter: float | None
    est_effective_ipc: float | None
    simd_utilization_ratio: float       # 0.0 (scalar) .. 1.0 (full native vector width)
    primary_regime: str
    bottleneck_flags: list[str] = field(default_factory=list)
    prescriptions: list[str] = field(default_factory=list)
    secondary_advice: str = ""          # a second independent lead, which prescriptions[1] repeats
    static_profile: StaticCodeProfile | None = None
    evidence_available: bool = False
    ranking_eligible: bool = False
    unavailable_reason: str = ""
    calibration_used: bool = False
    assumptions: list[str] = field(default_factory=lambda: [
        "Static regime hypothesis, not a measured bottleneck.",
        "Working set is supplied/estimated, not measured cache residency; tier assumes 85% usable cache capacity.",
        "CPU database latencies only; host memory calibration is not used.",
        "Heuristic-selected assembly region, not a measured hot loop or comparable whole-function work unit.",
        "Branch penalty assumes 12% misses on up to four data-dependent branches; not a measured miss rate.",
        "Excess load latency assumes one serial miss, or a 0.35 overlap factor without a serial chain.",
    ])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



def simd_target(profile) -> str:
    """The instruction set that reaches the profile's widest SIMD width.

    Profiles list a narrower set first (AVX2 before AVX-512, SSE4.2 before AVX2); naming it next
    to the wider width would ask for vectors that set does not have.
    """
    extensions = tuple(profile.simd_extensions)
    for bits, prefix in ((512, "AVX512"), (256, "AVX")):
        if profile.simd_width_bits >= bits:
            wide = [ext for ext in extensions if ext.startswith(prefix)]
            if wide:
                return wide[0]
    return extensions[0] if extensions else "SIMD"

def _classify_cache_tier(working_set_kb: float, cpu: CPUProfile) -> tuple[str, float]:
    l3_kb = cpu.l3_or_slc_mb * 1024.0
    if working_set_kb <= 0.85 * cpu.l1d_kb:
        return "L1D_RESIDENT", cpu.l1d_latency_cycles
    if working_set_kb <= 0.85 * cpu.l2_kb:
        return "L2_RESIDENT", cpu.l2_latency_cycles
    if working_set_kb <= 0.85 * l3_kb:
        return "L3_OR_SLC_RESIDENT", cpu.l3_slc_latency_cycles
    return "DRAM_SPILL", round(cpu.dram_latency_ns * cpu.peak_ghz, 1)


def _append_forensic_safety_flags(
    static_prof: StaticCodeProfile,
    flags: list[str],
    prescriptions: list[str],
) -> None:
    """Attach `OVERALIGNED_SLICE_VEC_CAST` and `NAN_SWALLOW_INTRINSIC` flags across all codegen-available paths."""
    if static_prof.unaligned_vec_accesses:
        by_param_oa: dict[str, tuple[int, int]] = {}
        for oa in static_prof.unaligned_vec_accesses:
            if not isinstance(oa, dict):
                continue
            p_nm = str(oa.get("parameter") or "<unknown>")
            req_a = int(oa.get("required_align") or 16)
            dec_e = int(oa.get("declared_elem_bytes") or 1)
            prev_oa = by_param_oa.get(p_nm)
            by_param_oa[p_nm] = (req_a, dec_e) if prev_oa is None else (max(prev_oa[0], req_a), min(prev_oa[1], dec_e))
        for p_nm in sorted(by_param_oa):
            req_a, dec_e = by_param_oa[p_nm]
            fl = f"OVERALIGNED_SLICE_VEC_CAST({p_nm}:align={req_a}>elem={dec_e}B)"
            if fl not in flags:
                flags.append(fl)
        prescriptions.append(
            "Replace over-aligned SIMD/word pointer casts with unaligned intrinsics (`vld1q_*` / `_mm256_loadu_*` / "
            "`std::memcpy` / `ptr::read_unaligned`) or guard with `(uintptr_t(ptr) & (ALIGN - 1)) == 0`; verify with `--check-unaligned`."
        )
    if static_prof.nan_swallow_ops:
        fl_nan = f"NAN_SWALLOW_INTRINSIC({','.join(static_prof.nan_swallow_ops)})"
        if fl_nan not in flags:
            flags.append(fl_nan)
        prescriptions.append(
            "Kernel uses NaN-absorbing `maxnum`/`minnum` (`fmaxf`/`f32::max`) without a surviving per-operand `isnan` guard "
            "(note `-ffast-math` deletes `v != v`): verify IEEE `NaN` propagation."
        )


def _loop_call_hypothesis(code: StaticCodeProfile) -> tuple[str, str] | None:
    calls = set(code.loop_callees)
    if calls & {"malloc", "calloc", "realloc", "free"}:
        return "ALLOCATION_IN_LOOP", "Check allocation frequency and reuse scratch storage if lifetimes allow."
    if calls & {"memcpy", "memmove", "memset"}:
        return "COPY_IN_LOOP", "Check for redundant copies. Write directly into the destination if aliasing permits."
    if calls & {"printf", "sprintf", "snprintf", "fprintf"}:
        return "FORMATTING_IN_LOOP", "Check the cost of formatting. Batch output or reuse invariant formatted values."
    if code.invariant_callees:
        return "INVARIANT_CALL_ARGUMENTS", (
            f"Check whether {', '.join(code.invariant_callees)} can be hoisted out of the loop. "
            "Verify pointees, side effects and zero-trip behavior before caching results.")
    if code.loop_calls:
        return "CALLS_IN_LOOP", (
            f"Profile {', '.join(code.loop_callees) or 'indirect calls'} inside the loop. "
            "Consider batching or inlining if call overhead dominates.")
    return None


def _work_hypotheses(code: StaticCodeProfile, cpu: CPUProfile) -> list[tuple[str, str]]:
    """Check for avoidable work before considering instruction scheduling.

    Independent leads are all returned: the function's own access pattern and
    algorithm first, then calls it makes, how often it is called, and last a
    layout change that pays off only when the loop runs often.
    """
    found = []
    scale = max(code.load_index_scales, default=0)
    if scale > cpu.cache_line_bytes:
        found.append(("STRIDED_ACCESS_LAYOUT", (
            f"Load address scales by {scale} bytes per index unit vs {cpu.cache_line_bytes} bytes per cache line. "
            "Try loop interchange for contiguous traversal or blocking if dependencies allow reordering.")))
    elif code.runtime_row_step:
        found.append(("STRIDED_ACCESS_LAYOUT", (
            "The inner loop steps by a row width known only at run time while an outer loop picks the column. "
            f"If a row is longer than {cpu.cache_line_bytes} bytes, try loop interchange for contiguous traversal "
            "or blocking if dependencies allow reordering.")))
    elif code.row_pointer_step:
        found.append(("STRIDED_ACCESS_LAYOUT", (
            "The inner loop goes to another row through its own pointer at every step while an outer loop picks the "
            "column. If it visits many rows, try loop interchange so that each row is read along, or blocking, "
            "if dependencies allow reordering.")))
    if code.nested_search:
        found.append(("NESTED_LINEAR_SEARCH", (
            "An inner loop searches an array from the start for each item of an outer loop. "
            "If the array can grow long, look the item up in a hash set or a sorted array instead.")))
    if code.pairwise_scan:
        found.append(("PAIRWISE_SCAN_ALGORITHM", (
            "Nested loops compare elements of the same array. Check for quadratic work. "
            "Try sorting a copy and scanning adjacent values, or use a set if order and memory allow.")))
    calls = _loop_call_hypothesis(code)
    if calls:
        found.append(calls)
    if code.repeated_callers:
        found.append(("REDUNDANT_PASS", (
            f"Caller {code.repeated_callers[0]} has multiple calls to {code.function_name} with the same arguments. "
            "Check for a redundant pass and reuse the previous result if inputs and side effects permit.")))
    elif code.invariant_callers:
        found.append(("CALLER_INVARIANT_ARGUMENTS", (
            f"Caller {code.invariant_callers[0]} passes loop-invariant arguments to {code.function_name}. "
            "Hoist the call and cache its result only if data and side effects permit, preserving zero-trip behavior.")))
    record = max(code.record_steps, default=0)
    if record > cpu.cache_line_bytes:
        found.append(("SPARSE_RECORD_ACCESS", (
            f"Each iteration moves {record} bytes but reads little of each {cpu.cache_line_bytes}-byte cache line. "
            "If this loop runs often, keep the values it reads in a compact array. "
            "If a caller repeats it for neighbouring values, handle those together instead.")))
    return found


def _capacity_text(est: CPUCostEstimate, cpu: CPUProfile) -> str:
    if est.working_set_kb is None:
        return "UNKNOWN (working set unknown)"
    return (f"{est.cache_residency_tier} (assumed ws={est.working_set_kb:.0f}KiB vs "
            f"L1D={cpu.l1d_kb}KiB/L2={cpu.l2_kb}KiB, modeled ~{est.modeled_random_load_cycles:.0f}c/load)")


def evaluate_cpu_cost(
    static_prof: StaticCodeProfile,
    cpu: CPUProfile | str,
    *,
    working_set_kb: float | None = None,
    forbid_unsafe: bool = False,
    family: str = "",
    measured: dict[str, float] | None = None,
) -> CPUCostEstimate:
    """Evaluate static hypotheses only; mismatched or unsupported evidence is capacity-only."""
    prof = resolve_cpu_profile(cpu) if isinstance(cpu, str) else cpu
    ws_kb = max(1.0, float(working_set_kb)) if working_set_kb is not None else None
    cache_tier, load_lat_cyc = _classify_cache_tier(ws_kb, prof) if ws_kb is not None else ("UNKNOWN", None)

    flags: list[str] = []
    prescriptions: list[str] = []

    missing_symbol = not static_prof.matched_symbol or (
        static_prof.num_basic_blocks == 0 and static_prof.asm_total_insns == 0
    )
    target_matches = static_prof.isa == prof.isa and static_prof.target_cpu_id == prof.cpu_id
    codegen_available = static_prof.available and not missing_symbol and target_matches
    mca_matches = (
        static_prof.mca.available
        and static_prof.mca.mcpu == prof.llvm_mcpu
        and static_prof.mca.effective_mcpu == prof.llvm_mcpu
        and static_prof.mca.mtriple == prof.llvm_mtriple
        and static_prof.mca.mca_cycles_per_iter > 0
    )
    sampled_release = static_prof.compile_provenance.get("kind") == "sampled_release"
    if sampled_release:
        region_matches = static_prof.mca.selection_method == "sampled_cfg_cycle"
        eligible = codegen_available and mca_matches and region_matches
        reason = "" if eligible else (
            static_prof.unavailable_reason or static_prof.mca.unavailable_reason
            or "Verified sampled call-free CFG cycle and matching ISA/MCA model required"
        )
        return CPUCostEstimate(
            cpu_id=prof.cpu_id, cpu_display_name=prof.display_name,
            function_name=static_prof.function_name, working_set_kb=round(ws_kb, 1) if ws_kb is not None else None,
            cache_residency_tier=cache_tier, modeled_random_load_cycles=load_lat_cyc,
            est_cycles_per_iter=round(static_prof.mca.mca_cycles_per_iter, 2) if eligible else None,
            est_effective_ipc=round(static_prof.mca.mca_ipc, 2) if eligible else None,
            simd_utilization_ratio=0.0,
            primary_regime="SAMPLED_RELEASE_CYCLE" if eligible else "SAMPLED_RELEASE_COST_UNAVAILABLE",
            bottleneck_flags=["SAMPLE_WEIGHTED_CFG_CYCLE"] if eligible else ["STATIC_CYCLE_ESTIMATE_UNAVAILABLE"],
            prescriptions=["Use fixed-work correctness and ABBA checks to test changes; sample weights are not branch-edge frequencies."],
            static_profile=static_prof, evidence_available=codegen_available,
            ranking_eligible=eligible, unavailable_reason=reason,
            assumptions=[
                "Cycle selected by exact release-PC sample weights within the verified artifact CFG.",
                "Periodic PC samples do not establish the executed branch path or iteration counts.",
                "MCA models the selected instruction body on the requested CPU, not measured runtime or causal stalls.",
                "Ordinary control transfers are excluded from MCA; cycles with calls or counter-updating branches are not costed.",
                "No IR analysis or compiler-target equivalence; zero IR counters mean unavailable, not absent operations.",
                "Working-set/cache tiers are assumptions and do not add penalties to this MCA-only cycle cost.",
                "Different selected cycles are not comparable whole-function work units.",
            ],
        )
    work = _work_hypotheses(static_prof, prof) if codegen_available else []
    leads = [advice for _, advice in work]
    if codegen_available and static_prof.loop_calls:
        flags.append(f"NON_INLINED_CALLS_IN_LOOP({static_prof.loop_calls})")
    if codegen_available and static_prof.loop_callees:
        flags.append(f"CALLS_IN_LOOP({', '.join(static_prof.loop_callees)})")
    measured = measured or {}
    ipc = measured.get("ipc") or 0
    low_ipc = 0 < ipc < 1 and prof.decode_width >= 4
    if low_ipc:
        flags.append(f"LOW_PROCESS_IPC({ipc:.3f})")
    if (measured.get("peak_rss_mb") or 0) * 1024 > prof.l2_kb:
        flags.append("PROCESS_RSS_EXCEEDS_L2")
    loop_region_matches = (
        static_prof.mca.selection_method == "cfg_cycle" if static_prof.num_loops > 0
        else static_prof.mca.selection_method == "straight_line_function"
    )
    if not codegen_available or not mca_matches or not loop_region_matches:
        reason = static_prof.unavailable_reason or (
            "Function identity absent or ambiguous" if missing_symbol else
            "Codegen target does not match requested CPU/ISA" if not target_matches else
            f"MCA selection {static_prof.mca.selection_method} does not identify "
            + ("a loop CFG cycle" if static_prof.num_loops > 0 else "a complete straight-line function") if not loop_region_matches else
            static_prof.mca.unavailable_reason or "Matching requested MCA model unavailable"
        )
        cap_flags: list[str] = []
        safety_presc: list[str] = []
        if codegen_available:
            _append_forensic_safety_flags(static_prof, cap_flags, safety_presc)
        for fl_existing in flags:
            if fl_existing not in cap_flags:
                cap_flags.append(fl_existing)
        cap_flags.append("STATIC_CYCLE_ESTIMATE_UNAVAILABLE")
        cap_presc = ([*leads, *safety_presc] if work else [*safety_presc, "Capacity hypothesis only; obtain matching function codegen and CPU model before static ranking."])
        return CPUCostEstimate(
            cpu_id=prof.cpu_id, cpu_display_name=prof.display_name,
            function_name=static_prof.function_name, working_set_kb=round(ws_kb, 1) if ws_kb is not None else None,
            cache_residency_tier=cache_tier, modeled_random_load_cycles=load_lat_cyc,
            est_cycles_per_iter=None, est_effective_ipc=None, simd_utilization_ratio=0.0,
            primary_regime=work[0][0] if work else "UNRESOLVED_OR_INLINED_SYMBOL" if missing_symbol else "CAPACITY_ONLY_UNAVAILABLE_TARGET_EVIDENCE",
            bottleneck_flags=cap_flags,
            prescriptions=cap_presc,
            secondary_advice=leads[1] if len(leads) > 1 else "",
            static_profile=static_prof, evidence_available=codegen_available, unavailable_reason=reason,
        )

    # Guard 2: Straight-line dispatcher / helper with zero loops
    if static_prof.num_loops == 0:
        sl_flags: list[str] = []
        sl_safety_presc: list[str] = []
        _append_forensic_safety_flags(static_prof, sl_flags, sl_safety_presc)
        sl_flags.append("NO_LOOP_IN_FUNCTION")
        sl_presc = (
            [*leads, *sl_safety_presc] if work else [
                *sl_safety_presc,
                "Function has no natural loops in IR (likely an outer wrapper or straight-line helper); "
                "inspect its loop-bearing callees instead.",
            ]
        )
        return CPUCostEstimate(
            cpu_id=prof.cpu_id,
            cpu_display_name=prof.display_name,
            function_name=static_prof.function_name,
            working_set_kb=round(ws_kb, 1) if ws_kb is not None else None,
            cache_residency_tier=cache_tier,
            modeled_random_load_cycles=load_lat_cyc,
            est_cycles_per_iter=round(static_prof.mca.mca_cycles_per_iter, 2),
            est_effective_ipc=round(static_prof.mca.mca_ipc, 2),
            simd_utilization_ratio=min(1.0, float(static_prof.max_simd_bits) / float(max(128, prof.vector_datapath_bits))),
            primary_regime=work[0][0] if work else "STRAIGHT_LINE_NO_LOOP",
            bottleneck_flags=sl_flags,
            prescriptions=sl_presc,
            secondary_advice=leads[1] if len(leads) > 1 else "",
            static_profile=static_prof,
            evidence_available=True,
            ranking_eligible=True,
        )

    simd_ratio = min(1.0, float(static_prof.loop_max_simd_bits) / float(max(128, prof.vector_datapath_bits)))
    if static_prof.loop_max_simd_bits == 0 and static_prof.swar_ctz_xor_ops > 0:
        simd_ratio = 0.50  # 64-bit SWAR word-at-a-time

    # Correctness / UB hazards come first in `bottleneck_flags` so Turn-2 `[:5]` never truncates them behind heuristic perf flags
    pre_flags: list[str] = []
    _append_forensic_safety_flags(static_prof, pre_flags, prescriptions)
    flags = [*pre_flags, *(f for f in flags if f not in pre_flags)]

    # Flag microarchitectural hazards
    if static_prof.loop_bounds_check_edges > 0:
        flags.append(f"STATIC_LOOP_BOUNDS_CHECKS({static_prof.loop_bounds_check_edges}_panic_edges)")
        prescriptions.append(
            "Hoist Rust slice bounds checks out of the inner loop using `chunks_exact(N)` or a single outer "
            "`if let Some(win) = slice.get(pos..pos + FIXED)` + `.try_into().unwrap()`."
        )

    if static_prof.asm_stack_spill_ops >= 6:
        flags.append(f"STACK_FRAME_TRAFFIC_OR_SPILLS({static_prof.asm_stack_spill_ops}_sp_ops)")
        prescriptions.append(
            "Reduce live temporaries or separate cold slow-path table setup behind a non-inlined function boundary to avoid stack spills."
        )

    if static_prof.loop_div_rem_ops > 0:
        flags.append(f"INT_DIV_OR_REM_IN_LOOP({static_prof.loop_div_rem_ops})")
        prescriptions.append(
            "Inspect compiler strength reduction before changing integer division/remainder. "
            "For a proven nonzero power-of-two divisor, unsigned remainder can use a mask and unsigned division a shift; "
            "other replacements must preserve signedness, rounding, overflow, and divide-by-zero behavior."
        )


    has_dep_gather = static_prof.loop_dependent_gather_loads > 0
    is_random_or_chained = (
        static_prof.has_loop_carried_load_chain
        or static_prof.has_loop_carried_cursor_chain
        or has_dep_gather
    )

    if ws_kb is not None and ws_kb > prof.l1d_kb:
        flags.append(f"WORKING_SET_EXCEEDS_L1D({ws_kb:.0f}KiB>{prof.l1d_kb}KiB->{cache_tier})")
        if ws_kb > prof.l2_kb:
            flags.append(f"WORKING_SET_EXCEEDS_L2({ws_kb:.0f}KiB>{prof.l2_kb}KiB)")

    if has_dep_gather:
        flags.append(f"DEPENDENT_HASH_OR_TABLE_GATHER({static_prof.loop_dependent_gather_loads}_loads)")

    if static_prof.has_loop_carried_load_chain:
        if static_prof.has_loop_carried_cursor_chain:
            flags.append("SERIAL_CURSOR_DEPENDENCY_CHAIN")
        else:
            flags.append("LOOP_CARRIED_LOAD_TO_ADDR_CHAIN")

    if static_prof.mca.available and static_prof.mca.dependency_stall_ratio >= 1.65:
        flags.append(f"MCA_DEPENDENCY_STALL({static_prof.mca.dependency_stall_ratio:.2f}x_over_port_floor)")

    data_branches = max((loop["data_branches"] for loop in static_prof.loop_metrics
                         if loop["data_branches"] > 2 * max(1, loop["selects"])), default=0)
    high_branchiness = data_branches >= 4
    if high_branchiness:
        flags.append(f"HIGH_INNER_LOOP_BRANCH_DENSITY({data_branches}_cond_br)")

    if static_prof.num_loops > 0 and static_prof.loop_max_simd_bits == 0 and static_prof.swar_ctz_xor_ops == 0 and not is_random_or_chained:
        flags.append("SCALAR_UNVECTORIZED_LOOP")
    elif static_prof.loop_max_simd_bits == 128 and prof.vector_datapath_bits >= 256:
        flags.append(f"NARROW_128B_SIMD_ON_{prof.simd_width_bits}B_CPU")

    # Same-target MCA simulation plus explicitly hypothetical cache/branch penalties.
    base_mca_cyc = static_prof.mca.mca_cycles_per_iter

    # `llvm-mca` assumes L1D hit latency (~4 cycles); add excess cache miss latency on random/chained loads!
    extra_mem_cyc = 0.0
    if is_random_or_chained and load_lat_cyc is not None and load_lat_cyc > prof.l1d_latency_cycles:
        serial_miss_penalty = load_lat_cyc - prof.l1d_latency_cycles
        # Serial chains and 2-stage hash->window gathers pay full dependent load latency unless hoisted/overlapped
        mlp_factor = 1.0 if (static_prof.has_loop_carried_load_chain or has_dep_gather) else 0.35
        extra_mem_cyc = serial_miss_penalty * mlp_factor

    extra_br_cyc = 0.0
    if high_branchiness:
        # Model ~12% misprediction rate on data-dependent inner-loop branches beyond loop latch
        extra_br_cyc = min(4, data_branches) * 0.12 * prof.branch_mispredict_cycles

    est_cyc = round(max(0.5, base_mca_cyc + extra_mem_cyc + extra_br_cyc), 2)
    loop_insns = max(1, static_prof.mca.loop_asm_insns or (static_prof.loop_int_alu_ops + static_prof.loop_scalar_loads + static_prof.loop_vec_loads + static_prof.loop_cond_branches))
    est_ipc = round(min(float(prof.decode_width), float(loop_insns) / est_cyc), 2)

    # Determine Primary Regime & Top Prescriptions
    if is_random_or_chained and cache_tier in ("L2_RESIDENT", "L3_OR_SLC_RESIDENT", "DRAM_SPILL") and (extra_mem_cyc >= 0.25 * base_mca_cyc or has_dep_gather):
        regime = "CACHE_OR_DRAM_LATENCY_BOUND"
        prescriptions.insert(0, "Check locality of dependent loads. Compact the data or overlap independent traversals.")
    elif is_random_or_chained or static_prof.mca.dependency_stall_ratio >= 1.65:
        regime = "SERIAL_DEPENDENCY_LATENCY_BOUND"
        if static_prof.has_loop_carried_cursor_chain:
            advice = "Inspect the data-dependent cursor update and move independent work off the critical path."
        elif static_prof.has_loop_carried_load_chain:
            advice = "Check pointer chasing. Improve node locality or interleave independent chains."
        elif has_dep_gather:
            advice = "Check dependent gathers. Batch independent indices to overlap loads."
        else:
            advice = "Inspect register dependencies. Split reductions into independent accumulators only if reassociation is valid."
        prescriptions.insert(0, advice)
    elif high_branchiness or static_prof.loop_bounds_check_edges >= 2:
        regime = "BRANCH_MISPREDICT_OR_BOUNDS_BOUND"
        prescriptions.insert(0, "Measure branch misses before replacing conditionals. Check for redundant bounds checks.")
    elif low_ipc:
        regime = "LOW_PROCESS_IPC"
        prescriptions.insert(0, "Low whole-process IPC alone cannot locate stalls. Check cache misses, access order and dependencies before SIMD.")
    elif static_prof.loop_max_simd_bits == 0 and static_prof.num_loops > 0:
        regime = "SCALAR_PORT_OR_MISSED_SIMD_BOUND"
        if forbid_unsafe:
            prescriptions.insert(
                0,
                "Unlock safe-Rust autovectorization (`#![forbid(unsafe_code)]`): process fixed `chunks_exact(64)` / `chunks_exact_mut(64)` tiles "
                "into local `[u8; 64]` arrays so LLVM lowers the loop to 128b NEON / 256b AVX2 vector loads & shuffles without bounds checks, or use 64-bit `u64` SWAR.",
            )
        else:
            prescriptions.insert(
                0,
                f"Vectorize the scalar loop across {prof.simd_width_bits}-bit SIMD lanes (autovectorization or `{simd_target(prof)}` intrinsics) "
                "and unroll 2-4 accumulators to saturate all vector pipes.",
            )
    elif static_prof.loop_max_simd_bits >= 128:
        regime = "SIMD_OR_MEMORY_BANDWIDTH_BOUND"
        prescriptions.insert(
            0,
            f"IR natural loops contain operations up to {static_prof.loop_max_simd_bits} bits (not measured hot-loop attribution; `est_ipc={est_ipc}`): focus on fusing multi-pass memory reads/writes "
            f"to stay inside {prof.l1d_kb} KiB L1D, eliminating stack temporaries, and tuning tile size (`32B`/`64B`/`128B`).",
        )
    else:
        regime = "UNCLASSIFIED"
        prescriptions.insert(0, "No supported loop regime identified; inspect the loop and workload before prescribing SIMD or bandwidth optimizations.")

    if work:
        regime = work[0][0]
        prescriptions = leads
    return CPUCostEstimate(
        cpu_id=prof.cpu_id,
        cpu_display_name=prof.display_name,
        function_name=static_prof.function_name,
        working_set_kb=round(ws_kb, 1) if ws_kb is not None else None,
        cache_residency_tier=cache_tier,
        modeled_random_load_cycles=load_lat_cyc,
        est_cycles_per_iter=est_cyc,
        est_effective_ipc=est_ipc,
        simd_utilization_ratio=round(simd_ratio, 2),
        primary_regime=regime,
        bottleneck_flags=flags,
        prescriptions=prescriptions[:4],
        secondary_advice=leads[1] if len(leads) > 1 else "",
        static_profile=static_prof,
        evidence_available=True,
        ranking_eligible=True,
    )


# ---------------------------------------------------------------------------
# Two-Phase & Multi-CPU LLM Synthesis Dossiers
# ---------------------------------------------------------------------------

def render_turn1_guardrails(
    cpu: CPUProfile | str,
    *,
    lang: str = "rust",
    forbid_unsafe: bool = False,
    working_set_kb: float | None = None,
    family: str = "",
    enable_specializations: bool = True,
) -> str:
    """Phase 1 (Turn-1) lean guardrail block (~115 tokens): protects edge-case parity while exposing tunable constants."""
    ch = resolve_cpu_profile(cpu) if isinstance(cpu, str) else cpu
    safety_rule = (
        "Crate enforces `#![forbid(unsafe_code)]` — DO NOT emit `unsafe` or `core::arch`; use `chunks_exact`, fixed-array `.try_into().unwrap()` after one `.get(...)` check, and `u64` SWAR (`from_le_bytes` + `trailing_zeros`)."
        if (lang == "rust" and forbid_unsafe)
        else f"Preserve exact public signature and safe boundary checks. If the hot loop is data-parallel, this CPU has up to `{simd_target(ch)}` ({ch.simd_width_bits}-bit SIMD); a serial dependency chain (hashes, bit readers) gains nothing from it."
    )
    ws_note = (
        f" Assumed table working set is ~{working_set_kb:.0f} KiB (not measured residency) vs `{ch.l1d_kb} KiB L1D` / `{ch.l2_kb} KiB L2`."
        if working_set_kb is not None
        else f" Cache budget: `{ch.l1d_kb} KiB L1D` ({ch.l1d_latency_cycles:.0f}c), `{ch.l2_kb} KiB L2` ({ch.l2_latency_cycles:.0f}c)."
    )
    edge_cases = "valid input ranges, aliasing rules, empty inputs and boundary sizes"
    if "lz4" in family.lower():
        edge_cases += ", including overlapping RLE offsets (offset < 16)"
    lines = [
        f"=== CPU X-RAY TURN-1 GUARDRAILS ({ch.display_name} | {ch.decode_width}-wide, SIMD={ch.simd_width_bits}b, L1D={ch.l1d_kb}KiB) ===",
        f"1. Edge-Case Correctness First: Preserve the exact function signature and respect {edge_cases}.{ws_note}",
        f"2. Codegen & SIMD Rule: {safety_rule}",
    ]
    if enable_specializations:
        knob = (
            "`const XRAY_TILE: usize = 64;` / `const XRAY_STEP: usize = 4;`"
            if lang == "rust"
            else "`#ifndef XRAY_TILE\\n#define XRAY_TILE 64\\n#endif`"
        )
        lines.append(
            f"3. Parametric Tuning Hook: If useful, expose 1-2 named compile-time constants ({knob}) so CPU X-Ray can compile-gate and ABBA-sweep variants across target CPUs."
        )
    return "\n".join(lines)


def render_compact_turn2_digest(
    source_path: str | Path,
    function_name: str,
    cpu: CPUProfile | str,
    *,
    working_set_kb: float | None = None,
    forbid_unsafe: bool = False,
    family: str = "",
    abba_result: Any | None = None,
    diff_verdict: Any | None = None,
    compile_commands: str | Path | None = None,
    translation_unit: str | Path | None = None,
    extra_cflags: list[str] | None = None,
    sampled_profile: str | Path | None = None,
) -> str:
    """Phase 2 (Turn-2+) surgical forensics block (~240 tokens): diff-test root cause + ABBA PMU counters + IR/MCA."""
    ch = resolve_cpu_profile(cpu) if isinstance(cpu, str) else cpu
    context_kwargs = {k: v for k, v in {
        "compile_commands": compile_commands, "translation_unit": translation_unit, "extra_cflags": extra_cflags,
        "sampled_profile": sampled_profile,
    }.items() if v is not None}
    sprof = analyze_source_function(source_path, function_name, cpu=ch, **context_kwargs)
    est = evaluate_cpu_cost(sprof, ch, working_set_kb=working_set_kb, forbid_unsafe=forbid_unsafe, family=family)

    lines: list[str] = [
        f"=== CPU X-RAY TURN-2 FORENSICS (`{function_name}` on {ch.display_name}) ===",
    ]
    lines.extend(_render_static_evidence(sprof))
    lines.append("Assumptions: " + " ".join(est.assumptions))
    if diff_verdict is not None:
        dd = diff_verdict.to_dict() if hasattr(diff_verdict, "to_dict") else dict(diff_verdict)
        if not dd.get("parity_passed"):
            lines.append(f"CRITICAL PARITY BUG [{dd.get('bug_category')}]: {dd.get('diagnostic_summary')}")
        else:
            lines.append("Parity Verifier: PASSED the supplied cases.")

    if abba_result is not None:
        ad = abba_result.to_dict() if hasattr(abba_result, "to_dict") else dict(abba_result)
        if ad.get("ok"):
            pcore = ad.get("min_pcore_share")
            pcore_text = "unavailable" if pcore is None else f"{pcore * 100:.1f}%"
            lines.append(
                f"Live ABBA PMU Counters [{ad.get('verdict')}]: wall={ad.get('wall_speedup'):.3f}x "
                f"({ad.get('candidate_median_ms'):.2f}ms vs {ad.get('baseline_median_ms'):.2f}ms), "
                f"cycles={ad.get('cycle_reduction_ratio'):.3f}x, insns_cand/base={ad.get('instruction_ratio_cand_over_base'):.3f}x, "
                f"IPC={ad.get('baseline_ipc'):.2f}->{ad.get('candidate_ipc'):.2f}, P-core={pcore_text}"
            )

    mca_s = (
        f"mca_cyc/iter={sprof.mca.mca_cycles_per_iter:.2f} (port_floor={sprof.mca.mca_block_rthroughput:.2f}, "
        f"dep_stall={sprof.mca.dependency_stall_ratio:.2f}x, mca_ipc={sprof.mca.mca_ipc:.2f})"
        if sprof.mca.available
        else "mca=unavailable"
    )
    if sprof.compile_provenance.get("kind") == "sampled_release":
        lines.append(f"Sample-guided release model: {est.primary_regime} | {mca_s}; IR-derived metrics unavailable")
    else:
        lines.append(
            f"Static regime hypothesis: {est.primary_regime} | capacity hypothesis={_capacity_text(est, ch)} | "
            f"loops={sprof.num_loops} (depth={sprof.max_loop_depth}), loop_max_simd={sprof.loop_max_simd_bits}b, function_max_simd={sprof.max_simd_bits}b, "
            f"vec_ld/st={sprof.loop_vec_loads}/{sprof.loop_vec_stores}, scalar_ld={sprof.loop_scalar_loads}, "
            f"swar_ctz={sprof.swar_ctz_xor_ops}, cond_br={sprof.loop_cond_branches}, bounds_panics={sprof.loop_bounds_check_edges} | {mca_s}"
        )
    if est.unavailable_reason:
        lines.append("Unavailable cycle evidence: " + est.unavailable_reason)
    if est.bottleneck_flags:
        lines.append("Actionable Flags: " + ", ".join(est.bottleneck_flags[:5]))
    if est.prescriptions:
        lines.append("Top Prescription: " + est.prescriptions[0])
    if est.secondary_advice:
        lines.append("Also Consider: " + est.secondary_advice)
    return "\n".join(lines)


def _render_static_evidence(sprof: StaticCodeProfile) -> list[str]:
    provenance = sprof.compile_provenance
    sampled_release = provenance.get("kind") == "sampled_release"
    lines = [
        f"Compiler evidence [{sprof.target_cpu_id or 'unknown target'}]: available={sprof.available}, "
        f"matched_symbol={sprof.matched_symbol or 'unavailable'}, ISA={sprof.isa}, backend={sprof.compile_backend}",
        f"Compile provenance: {provenance.get('kind', 'unspecified')}; "
        f"compiler={provenance.get('compiler', 'unknown')} {provenance.get('compiler_version', '')}; "
        f"flags={provenance.get('flags', [])}; source={provenance.get('entry', provenance.get('artifact', 'unknown'))}",
        "Evidence limitations: " + provenance.get("limitations", "Build provenance unavailable; production equivalence not established."),
        (
            f"Release ASM: instructions={sprof.asm_total_insns}, vector instructions={sprof.asm_simd_insns}, "
            f"stack operations={sprof.asm_stack_spill_ops}; IR metrics unavailable"
            if sampled_release else
            f"Static IR/ASM: bbs={sprof.num_basic_blocks}, loops={sprof.num_loops} (depth={sprof.max_loop_depth}), "
            f"loop_max_simd={sprof.loop_max_simd_bits}b, function_max_simd={sprof.max_simd_bits}b, function_asm_simd_insns={sprof.asm_simd_insns}/{sprof.asm_total_insns}, "
            f"bounds_panics_in_loop={sprof.loop_bounds_check_edges}, sp_ops={sprof.asm_stack_spill_ops}, "
            f"load_chain={sprof.has_loop_carried_load_chain}, cursor_chain={sprof.has_loop_carried_cursor_chain}"
        ),
    ]
    if sprof.simd_summary:
        summary = sprof.simd_summary
        lines.append(
            f"SIMD static mix: kinds={summary['kind_counts']}; families={summary['family_counts']}; "
            f"operand/lane widths (bits)={summary['width_counts']}; scalable={summary['scalable_instruction_count']}. "
            "Instruction counts are not lane utilization, hotness, or measured throughput."
        )
        for recommendation in sprof.simd_recommendations:
            lines.append(
                f"SIMD hypothesis [{recommendation['id']}]: {recommendation['hypothesis']} "
                f"Evidence: {recommendation['evidence']} Validate: {recommendation['validation']}"
            )
    if sampled_release:
        lines.append(
            f"Sampled selection: {provenance.get('selection_basis', 'unavailable')}; "
            f"cycle weight={provenance.get('selected_sample_weight', 0)}/{provenance.get('total_sample_weight', 0)}; "
            f"addresses={', '.join(provenance.get('selected_addresses', [])[:8])}"
        )
        if any(search.get("search_truncated") for search in provenance.get("searches") or []):
            lines.append("Cycle search stopped at its limits before covering every path; "
                         "a hotter or longer cycle may exist.")
        call_sites = provenance.get("call_sites", [])
        if call_sites:
            lines.append(f"Selected-cycle calls ({len(call_sites)} total; not measured call frequencies):")
            for site in call_sites[:4]:
                target = site["target_symbol"] or (
                    f"{site['target_address']} (symbol unavailable)"
                    if site["target_address"] else "indirect target unresolved"
                )
                lines.append(f"  {site['object_address']}: {site['instruction']} -> {target}")
            if len(call_sites) > 4:
                lines.append("  Remaining call sites are retained in JSON compile_provenance.call_sites.")
    selection = provenance.get("function_selection")
    if selection and selection["selected_symbol"]:
        selected = next(item for item in selection["candidates"] if item["symbol"] == selection["selected_symbol"])
        lines.append("Selected compiler identity: " + selected["demangled"])
    if sprof.unavailable_reason:
        lines.append("Unavailable codegen: " + sprof.unavailable_reason)
    if sprof.mca.available:
        label = "Sample-guided release" if sampled_release else "Heuristic-region"
        limit = "sample-weighted candidate cycle, not a measured path" if sampled_release else "not measured hotness"
        lines.append(
            f"{label} llvm-mca: requested={sprof.mca.mcpu}, effective={sprof.mca.effective_mcpu}, "
            f"triple={sprof.mca.mtriple}, cycles/iter={sprof.mca.mca_cycles_per_iter:.2f}, "
            f"port_rthroughput={sprof.mca.mca_block_rthroughput:.2f}, "
            f"dep_stall_ratio={sprof.mca.dependency_stall_ratio:.2f}x; selection={sprof.mca.selection_method}; {limit}"
        )
        if sprof.mca.loop_asm_preview:
            lines.append(f"  {label} ASM Preview ({limit}): " + " ; ".join(sprof.mca.loop_asm_preview[:8]))
    else:
        if sprof.mca.loop_asm_preview:
            lines.append("  ASM Preview (uncosted): " + " ; ".join(sprof.mca.loop_asm_preview))
        lines.append("llvm-mca unavailable: " + (sprof.mca.unavailable_reason or "No simulation evidence"))
    if sprof.vectorized_remarks:
        lines.append("  Vectorized Remarks: " + " | ".join(sprof.vectorized_remarks[:2]))
    if sprof.missed_vectorize_remarks:
        lines.append("  Missed-SIMD Remarks: " + " | ".join(sprof.missed_vectorize_remarks[:2]))
    if sprof.unaligned_vec_accesses:
        # Each parameter's first (strictest) finding before any parameter's second.
        rank: dict[str, int] = {}
        ranked = []
        for u in sprof.unaligned_vec_accesses:
            name = str(u.get("parameter", "?"))
            rank[name] = rank.get(name, 0) + 1
            ranked.append((rank[name], u))
        ranked.sort(key=lambda pair: pair[0])
        oa_s = ", ".join(
            f"{u.get('parameter', '?')}:{u.get('op', 'load')}({u.get('ir_type', '?')}, align={u.get('required_align')} > {u.get('declared_elem_bytes')}B)"
            for _, u in ranked[:4]
        )
        if len(ranked) > 4:
            oa_s += f" (+{len(ranked) - 4} more)"
        lines.append("  Overaligned Vector Accesses: " + oa_s)
    if sprof.nan_swallow_ops:
        lines.append("  NaN-Absorbing Intrinsics: " + ", ".join(sprof.nan_swallow_ops))
    return lines


def render_synthesis_dossier(
    source_path: str | Path,
    function_name: str,
    target_cpus: list[str | CPUProfile],
    *,
    working_set_kb: float | None = None,
    family: str = "",
    include_extracted_chunk: bool = True,
    amdahl_entry: dict[str, Any] | None = None,
    compile_commands: str | Path | None = None,
    translation_unit: str | Path | None = None,
    extra_cflags: list[str] | None = None,
    sampled_profile: str | Path | None = None,
) -> str:
    """Produce a comprehensive multi-CPU Synthesis Dossier combining chunk context, IR/ASM/MCA, and cache physics."""
    src = Path(source_path).resolve()
    cpus = [resolve_cpu_profile(c) if isinstance(c, str) else c for c in (target_cpus or ["local"])]

    context_kwargs = {k: v for k, v in {
        "compile_commands": compile_commands, "translation_unit": translation_unit, "extra_cflags": extra_cflags,
    }.items() if v is not None}
    if sampled_profile is not None:
        return "\n\n".join([
            f"=== CPU X-RAY SAMPLED RELEASE DOSSIER: `{function_name}` ===",
            "The retained release artifact is analyzed without recompilation; current source contents and build flags are not verified.",
            *(render_compact_turn2_digest(
                src, function_name, ch, working_set_kb=working_set_kb,
                family=family, sampled_profile=sampled_profile, **context_kwargs,
            ) for ch in cpus),
        ])
    chunk: ExtractedChunk | None = None
    chunk_error = ""
    try:
        chunk_root = src.parent if src.is_file() and src.suffix == ".rs" else src
        chunk = extract_optimization_chunk(chunk_root, function_name, cpu=cpus[0], **context_kwargs)
    except CPreprocessingError:
        raise
    except (ValueError, OSError) as exc:
        chunk_error = str(exc)

    if chunk and chunk.language == "zig":
        return "\n\n".join([
            f"=== CPU X-RAY ZIG SOURCE CONTEXT: `{function_name}` ===",
            "Synthetic Zig compiler analysis is unavailable. Build using the project's toolchain "
            "with full DWARF; capture discover --instructions and supply --sampled-profile "
            "for verified release instructions, inline chains and CFG analysis.",
            *([chunk.assembled_prompt_chunk] if include_extracted_chunk else []),
        ])
    ws_kb = working_set_kb
    if ws_kb is None and chunk and chunk.table_footprints:
        ws_kb = sum(chunk.table_footprints.values()) / 1024.0

    forbid_unsafe = chunk.forbid_unsafe if chunk else False
    lang = chunk.language if chunk else ("rust" if src.suffix == ".rs" else "c")
    target_file = Path(chunk.preprocessing_provenance.get("entry", chunk.file_path)) if chunk else src

    lines: list[str] = [
        f"=== CPU X-RAY SYNTHESIS DOSSIER: `{function_name}` ===",
        ("Working-set assumption: unknown." if ws_kb is None else
         f"Working-set assumption: {ws_kb:.1f} KiB "
         f"({'caller supplied' if working_set_kb is not None else 'static table footprints'}); not measured cache residency."),
    ]
    if chunk_error:
        lines.append(f"Source extraction unavailable [{cpus[0].cpu_id}]: {chunk_error}; requested-symbol synthetic codegen only, without extracted source invariants.")
    if chunk and chunk.preprocessing_provenance:
        lines.append(f"Initial source/working-set context: {cpus[0].cpu_id}; C definitions are re-extracted independently for every target.")
    if amdahl_entry:
        factors = []
        for key, precision in (
            ("amdahl_speedup_if_1_5x", 3), ("amdahl_speedup_if_2_0x", 3), ("amdahl_max_ceiling", 2),
        ):
            value = amdahl_entry.get(key)
            factors.append("unavailable" if value is None else f"{value:.{precision}f}x")
        lines.append(
            f"Outer-Layer Hotspot Evidence: rank=#{amdahl_entry.get('rank', '?')} | "
            f"exclusive sample share={amdahl_entry.get('exclusive_pct', 0):.1f}% "
            f"(inclusive={amdahl_entry.get('inclusive_pct', 0):.1f}%) | "
            f"whole-program speedup if 1.5x={factors[0]}, if 2.0x={factors[1]} (ceiling={factors[2]})"
        )
        if "unavailable" in factors:
            lines.append("Amdahl leverage unavailable: raw thread-stack sample shares are not established CPU-work shares.")

    if chunk:
        inv: list[str] = [f"file={Path(chunk.file_path).name}:{chunk.start_line}-{chunk.end_line}", f"lang={chunk.language}"]
        if chunk.forbid_unsafe:
            inv.append("#![forbid(unsafe_code)]")
        if chunk.msrv:
            inv.append(f"MSRV={chunk.msrv}")
        if chunk.table_footprints:
            tf = ", ".join(f"{k}={v/1024.0:.1f}KiB" for k, v in chunk.table_footprints.items())
            inv.append(f"tables=[{tf}]")
        lines.append("Crate & Chunk Invariants: " + " | ".join(inv))

    lines.append("\n--- Cross-CPU Static Hypotheses (independent codegen per target) ---")
    for cpu_index, ch in enumerate(cpus):
        target_chunk = chunk
        if cpu_index and (not chunk or chunk.language != "rust"):
            try:
                target_chunk = extract_optimization_chunk(chunk_root, function_name, cpu=ch, **context_kwargs)
            except CPreprocessingError:
                raise
            except (ValueError, OSError) as exc:
                target_chunk = None
                lines.append(f"Source extraction unavailable [{ch.cpu_id}]: {exc}; requested-symbol synthetic codegen only, without extracted source invariants.")
        analysis_file = Path(target_chunk.preprocessing_provenance.get("entry", target_chunk.file_path)) if target_chunk else target_file
        sprof = analyze_source_function(analysis_file, function_name, cpu=ch, **context_kwargs)
        lines.extend(_render_static_evidence(sprof))
        target_ws = working_set_kb
        if target_ws is None and target_chunk and target_chunk.table_footprints:
            target_ws = sum(target_chunk.table_footprints.values()) / 1024.0
        est = evaluate_cpu_cost(sprof, ch, working_set_kb=target_ws, forbid_unsafe=forbid_unsafe, family=family)
        cycle_text = "unavailable (capacity-only)" if est.est_cycles_per_iter is None else f"{est.est_cycles_per_iter:.2f}"
        ipc_text = "unavailable" if est.est_effective_ipc is None else f"{est.est_effective_ipc:.2f}"
        lines.append(
            f"[{ch.cpu_id} | {ch.display_name}] regime hypothesis={est.primary_regime} | "
            f"capacity hypothesis={_capacity_text(est, ch)} | "
            f"est_cyc/iter={cycle_text}, est_ipc={ipc_text}, simd_util={est.simd_utilization_ratio:.2f}"
        )
        lines.append("  Assumptions: " + " ".join(est.assumptions))
        if est.unavailable_reason:
            lines.append("  Unavailable cycle evidence: " + est.unavailable_reason)
        if est.bottleneck_flags:
            lines.append("  Flags: " + ", ".join(est.bottleneck_flags))
        for p_idx, presc in enumerate(est.prescriptions[:3 if est.secondary_advice else 2], start=1):
            lines.append(f"  Action {p_idx}: {presc}")
        if include_extracted_chunk and target_chunk and target_chunk.language != "rust":
            lines.append(f"\n--- Active source context [{ch.cpu_id}] ---\n" + target_chunk.assembled_prompt_chunk)

    for ch in cpus:
        lines.append("")
        lines.append(render_cpu_idiom_sheet(ch, lang=lang, forbid_unsafe=forbid_unsafe, family=family))

    if include_extracted_chunk and chunk and chunk.language == "rust":
        lines.append("\n" + chunk.assembled_prompt_chunk)

    return "\n".join(lines)
