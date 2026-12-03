# Wiring `cpu-xray` into an LLM Optimization Loop

This guide shows how an autonomous agent or Python evaluation harness uses `cpu-xray` to optimize a multi-file Rust, C, or C++ codebase without blowing out prompt context or introducing subtle tail/SIMD regressions.

---

## Why Naive "Whole-File + Benchmark" Loops Stall on CPU Code

1. **Context Dilution & Wrapper Distortion:** Passing a 2,000-line file (`block.rs` or `hc.rs`) overloads the model; conversely, trusting raw profiler symbol names under `lto = "thin"` hands the model a 15-line `#[inline(never)]` wrapper (`decode_mapped_input`) instead of the generic loop (`decode_core`) inlined inside it.
2. **Blindness to Cache Cliffs:** Without knowing that `HcTables` allocates `1,152 KiB` (`1 << 18` `u32` + `1 << 16` `u16`), an LLM cannot reason about why random probes hit `Apple M2 Max`'s `16 MiB` L2 (`~15–22` cycles) while spilling out of `Intel Kaby Lake`'s `256 KiB` L2 into `8 MiB` L3 (`~42+` cycles).
3. **Shaving Instructions on a Serial Dependency Chain:** When a loop is latency-bound on a carried load/cursor chain (`llvm-mca` `dependency_stall_ratio >= 1.65x`), deleting non-critical ALU ops yields `0%` speedup. Only shortening the chain, pre-indexing transitions, or overlapping `4–8` independent probes in the core's MSHRs moves wall time.
4. **Silent Tail & Wildcopy Bugs:** CPU SIMD/SWAR rewrites disproportionately fail on `0B`, `<16B` sub-vector slices, odd prime tails (`79B`), or overlapping `offset < 16` RLE match copies, or clobber bytes immediately past `out[..n]`.

---

## Reference Python Loop (2-Turn Guardrail -> Forensics -> ABBA Gate)

```python
from pathlib import Path
from cpu_xray.hotspot import discover_hotspots_live, extract_optimization_chunk
from cpu_xray.cost_model import render_turn1_guardrails, render_compact_turn2_digest
from cpu_xray.diff_tester import run_differential_micro_fuzz
from cpu_xray.profiler import run_abba_comparison

# ---------------------------------------------------------------------------
# Stage 0 (Outer Layer): Profile live binary -> pick highest-leverage hotspot
# ---------------------------------------------------------------------------
repo = Path("../lz4r")
core_src = repo / "crates" / "lz4r-core" / "src"
bench_cmd = [
    str(repo / "target/release/lz4r-bench"),
    "spin",
    str(repo / "testdata/silesia/dickens"),
    "9", "1", "1",
]

report = discover_hotspots_live(bench_cmd, cwd=repo, sample_seconds=1)
top = next(h for h in report.hotspots if "lz4r_core" in h.demangled)
print(f"Selected {top.demangled} ({top.exclusive_pct}% excl, {top.amdahl_speedup_if_2_0x}x whole-prog @2x)")

# Unwraps 0-loop wrappers (`decode_mapped_input` -> `decode_core`) and computes table KiB!
chunk = extract_optimization_chunk(core_src, top.source_location or top.bare_name)
ws_kb = (sum(chunk.table_footprints.values()) / 1024.0) if chunk.table_footprints else 32.0

# ---------------------------------------------------------------------------
# Turn 1: Lean Guardrails (~115 tokens) + Self-Contained Chunk
# ---------------------------------------------------------------------------
turn1_prompt = (
    render_turn1_guardrails(
        "m2_max",
        lang=chunk.language,
        forbid_unsafe=chunk.forbid_unsafe,
        working_set_kb=ws_kb,
        family="lz4",
    )
    + "\n\n"
    + chunk.assembled_prompt_chunk
)

# ... Query LLM -> write candidate implementation to `cand.rs` ...

# ---------------------------------------------------------------------------
# Verification Gate: 7-Regime Canary Micro-Fuzzer + Palindromic ABBA PMU Timing
# ---------------------------------------------------------------------------
# For isolated byte-transform / byte-reduce kernels:
verdict = run_differential_micro_fuzz(
    "baseline_fn.rs",
    "cand_fn.rs",
    function_name=chunk.target_function,
    abi="byte_transform",
    run_abba_on_pass=True,
    abba_rounds=3,
)

# Or for whole-crate builds, run `cargo test` followed by `run_abba_comparison`:
# abba = run_abba_comparison(baseline_bench_cmd, candidate_bench_cmd, rounds=3, cwd=repo)

# ---------------------------------------------------------------------------
# Turn 2 (if parity failed OR speedup < threshold): Surgical Forensics (~230 tok)
# ---------------------------------------------------------------------------
if not verdict.parity_passed or (verdict.abba_result and verdict.abba_result.verdict != "VERIFIED_FASTER"):
    turn2_feedback = render_compact_turn2_digest(
        "cand_fn.rs",
        chunk.target_function,
        "m2_max",
        working_set_kb=ws_kb,
        forbid_unsafe=chunk.forbid_unsafe,
        family="lz4",
        abba_result=verdict.abba_result,
        diff_verdict=verdict,
    )
    print(turn2_feedback)
```

---

## Interpreting Key Telemetry Signals

| Signal | Threshold / Value | Meaning & Optimization Action |
|---|---|---|
| `pcore_cycle_share` | `< 0.90` | macOS scheduled part of the run onto Efficiency cores (`Blizzard`/`Icestorm`). Reject timing sample or re-run when `quiet_for_timing == True`. |
| `mca.dependency_stall_ratio` | `>= 1.65x` | `llvm-mca` simulated cycles/iter significantly exceed execution-port `Block RThroughput`: a loop-carried dependency chain dominates. Unroll multiple accumulators, pre-index cursor jumps, or batch probes. |
| `cache_residency_tier` | `L2_RESIDENT` / `L3_OR_SLC_RESIDENT` / `DRAM_SPILL` | Hot working set (`working_set_kb`) exceeds `0.85 * l1d_kb`. Compress table entries (`u32` -> `u16`), tune `HASH_LOG` per CPU, pack 64B cache-line buckets, or overlap `4–8` MSHR misses. |
| `loop_bounds_check_edges` | `> 0` | Rust `panic_bounds_check` / `slice_index_len_fail` branches remain inside natural loops, splitting basic blocks and blocking LLVM `loop-vectorize`. Hoist `.chunks_exact(N)` or outer `.get(pos..pos + K)`. |
| `bug_category` (`diff-test`) | `CANARY_OOB_OVERWRITE` | Candidate's `16B`/`32B` wildcopy wrote past `&mut out[..r_n]` into `0xEF` guard bytes. Guard tail stores when `out.len() - op < VEC_WIDTH`. |
| `bug_category` (`diff-test`) | `OVERLAP_RLE_CORRUPTION` | Candidate passed random/aligned inputs but failed periodic `rle_overlap_257b`. Handle `offset < 16` overlapping match copies separately from `>= 16` wide copies. |
