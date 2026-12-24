# CPU X-Ray 5-Regime Optimization Playbook

Reference sheet for translating `cpu-xray analyze` / `dossier` regimes into concrete Rust, C, and C++ transformations.
These signatures generate hypotheses, not measured bottleneck diagnoses. Confirm exact build/symbol provenance and test each transform with equal-work timings. Static capacity tiers do not establish cache-miss rates; calibrated host latencies are separate evidence.
Function-wide `max_simd_bits` is not loop evidence. Use `loop_max_simd_bits`; a vectorized prologue cannot make a scalar loop vectorized. MCA dependency ratios qualify as loop evidence only for `selection_method == "cfg_cycle"` with matching target identity. Fallbacks and `cfg_cycle_with_calls` remain diagnostics; `straight_line_function` is a complete nonloop block, not loop evidence. `UNCLASSIFIED` means none of these hypotheses is established, not bandwidth-bound by default.

---

## 1. `SERIAL_DEPENDENCY_LATENCY_BOUND`
**Signature:** `has_loop_carried_load_chain == True` or `has_loop_carried_cursor_chain == True` or `mca.dependency_stall_ratio >= 1.65x`, while `cache_residency_tier == "L1D_RESIDENT"`.
- **Why naive edits fail:** Out-of-order cores (8-wide M2, 10-wide M4, 6-wide Zen 4) have idle ALU pipes waiting on the critical register/load chain. Deleting off-critical-path instructions produces `0%` speedup.
- **High-leverage transforms:**
  - **Scalar reductions:** Split `acc` into `4` independent accumulators (`acc0, acc1, acc2, acc3`) and combine after the loop.
  - **Variable-step cursor parsing (e.g. LZ4/varint headers):** Precompute a small L1-resident (`<= 2–4 KiB`) successor/transition table over a bounded window, or decode 2–4 independent streams/blocks concurrently.
  - **Hash-chain walks:** Prune chain steps early (check tag byte, best-length `src[cand + best_len] == src[ip + best_len]` precheck before full `count_eq`, or cap fruitless steps).

---

## 2. `CACHE_OR_DRAM_LATENCY_BOUND`
**Signature:** `cache_residency_tier` in `("L2_RESIDENT", "L3_OR_SLC_RESIDENT", "DRAM_SPILL")` on random/hashed accesses (`WORKING_SET_EXCEEDS_L1D` / `WORKING_SET_EXCEEDS_L2`).
- **Cross-CPU trap:** Apple Silicon P-cores have `128 KiB` L1D and `12–16 MiB` L2, whereas Intel Skylake/Kaby Lake has `32 KiB` L1D and `256 KiB` L2! A `512–1,152 KiB` table sits comfortably in M2 L2 (`~15–22c`) while spilling to L3 (`~42c+`) on Intel x86.
- **High-leverage transforms:**
  - **Shrink entry width:** Replace `u32` absolute positions with `u16` window-relative offsets where format window `<= 64 KiB`.
  - **Cache-line-native buckets:** Co-locate `tags: [u8; 12..16]` and `pos: [u32; 12]` inside one `#[repr(C, align(64))]` 64-byte struct so a probe touches 1 cache line instead of 2+ tables.
  - **Exploit MSHR Memory-Level Parallelism:** Issue `4–8` independent hash/bucket loads per wave before consuming results (`6.8x` measured latency hiding on M2 Max).
  - **Per-ISA sizing:** Use `#[cfg(target_arch = "x86_64")]` smaller `HASH_LOG` if needed after verifying ratio impact.

---

## 3. `BRANCH_MISPREDICT_OR_BOUNDS_BOUND`
**Signature:** `loop_cond_branches >= 4` with low `csel`/`cmov`, or `loop_bounds_check_edges > 0` (`STATIC_LOOP_BOUNDS_CHECKS`).
- **High-leverage transforms:**
  - **Eliminate Rust `panic_bounds_check` in loops:**
    - Use `slice.chunks_exact(64)` / `chunks_exact_mut(64)` for fixed-stride loops.
    - For variable cursor loops (`Emitter` / block decoders), guard an entire fast-path iteration with **one** outer `if let Some(win) = out.get_mut(op..op + 19)` + `let d: &mut [u8; 19] = win.try_into().unwrap();` so all inner fixed offsets compile to plain unguarded loads/stores.
  - **Fast-path wildcopy split:** Separate the `90%+` common case (e.g. `lit_len < 15 && match_len < 15 && offset >= 16`) with fixed 16-byte copy stores from the rare continuation/overlap slow path.
  - **Branchless clamping/selection:** Express short clamps with `.min()` / `.max()` or ternary conditions without side effects so LLVM emits `csel` / `cmov`.

---

## 4. `SCALAR_PORT_OR_MISSED_SIMD_BOUND`
**Signature:** `loop_max_simd_bits == 0`, `swar_ctz_xor_ops == 0`, no carried pointer chase (`SCALAR_UNVECTORIZED_LOOP`).
- **Under `#![forbid(unsafe_code)]` (Safe Rust):**
  - Stage fixed `[u8; 64]` tiles inside `chunks_exact(64)` / `chunks_exact_mut(64)` loops — LLVM auto-lowers fixed-size byte permutations and arithmetic to 128-bit NEON (`ld1`/`zip`/`tbl`) and 256-bit AVX2 without `unsafe`.
  - For byte-equality / prefix-match scanning with early exit (which LLVM `loop-vectorize` rejects due to early exit!), use **64-bit SWAR**:
    ```rust
    let x = u64::from_le_bytes(a[..8].try_into().unwrap())
        ^ u64::from_le_bytes(b[..8].try_into().unwrap());
    if x != 0 {
        return (x.trailing_zeros() >> 3) as usize; // little-endian byte index
    }
    ```
- **When `unsafe` / C intrinsics are allowed:**
  - **AArch64 NEON:** `vld1q_u8`, `vcmeqq_u8` + `vshrn_n_u16` (`4`-bit per byte bitmask in a `u64` — faster than horizontal reductions!), `vqtbl1q_u8` (`16B` register LUT).
  - **x86-64 AVX2:** `_mm256_loadu_si256`, `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` + `_tzcnt_u32`, `_mm256_shuffle_epi8`.

---

## 5. `SIMD_OR_MEMORY_BANDWIDTH_BOUND`
**Signature:** `loop_max_simd_bits >= 128`, `dep_stall_ratio <= 1.25x`, `loop_bounds_check_edges == 0`.
- **High-leverage transforms:**
  - **Fuse multi-pass traversals:** Never write an intermediate plane/tile buffer to DRAM/L2 only to re-read it in the next pass; fuse classify + shuffle or checksum + copy in `32–64 KiB` L1D-sized chunks.
  - **Eliminate stack spills (`STACK_FRAME_TRAFFIC_OR_SPILLS`):** Move large stack arrays (`[u16; 1024]`) or cold fallback setup across an `#[inline(never)]` call boundary so register allocation in the hot loop stays spill-free.

---

## 6. Apple Silicon Hybrid GPU/ANE Host Helpers & Benchmark Hygiene

- **`4×4` / `8×4` ARM64 NEON Planar Transpose (`FP32 <-> FP16` `[1, C, 1, T]`):**
  - Feeding Apple Neural Engine `IOSurface` planes (`64-byte` aligned row strides) with scalar channel-outer loops thrashes cache lines (`scale > 64B`). Load `4` token rows of `4` channels via `vld1q_f32`, convert with `vcvt_f16_f32`, transpose in registers (`vtrn1_u16`/`vtrn2_u16`, `vtrn1_u32`/`vtrn2_u32`), and emit contiguous `vst1_u16` planar rows (`4–9x` speedup, `0`-ULP exact).
- **Symmetric Group-`128` / Group-`16` `INT8` Pre-Quantization (`FP32 -> INT8 + scale`):**
  - Use 4-way unrolled `vabsq_f32` + `vmaxq_f32` + `vmaxvq_f32` for group `amax`, compute exact IEEE `amax / 127.0f` scale, and convert via `vcvtnq_s32_f32` (`fcvtns` exact IEEE round-to-nearest-even) + `vqmovn_s32`/`vqmovn_s16` saturating pack.
- **`64`-Bit Word-Parallel `popcount` Binary Shortlist (`#![forbid(unsafe_code)]` Safe Rust / C11):**
  - Process packed `1`-bit weight sketches against `4` activation bit-planes in `chunks_exact(8)` (`u64::from_le_bytes`) accumulating `(w64 & p_b).count_ones() << b` (`8–14x` over byte loops with zero bounds checks).
- **XNU CLPC P-Core QoS & App-Nap Suppression:**
  - `cpu_runner` promotes itself and exec'd children to `QOS_CLASS_USER_INTERACTIVE` and `run_abba_comparison` holds `caffeinate -i -w <pid>` on macOS so XNU never migrates sustained loops onto E-cores mid-ABBA. When benchmarking engines with shader/model caches, pass fail-closed cache guards (e.g. `-no_cache_mutations`) so timing runs never mutate user caches.
