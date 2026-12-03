---
name: cpu-xray
description: >-
  Profile, diagnose, and optimize CPU-intensive Rust, C, and C++ code using CPU X-Ray's hardware PMU
  counters, DWARF hotspot attribution, LLVM-IR/ASM/llvm-mca compiler forensics, multi-CPU cache/SIMD cost
  modeling, canary edge-case verification, and palindromic ABBA benchmarking. Use this skill whenever the
  user asks to speed up CPU code, optimize loops or algorithms, vectorize with SIMD/NEON/AVX2/SWAR, reduce
  L1/L2 cache misses or branch mispredictions, or benchmark candidate CPU optimizations.
---

# CPU X-Ray Optimization Runbook

Use [`./scripts/cpu-xray`](./scripts/cpu-xray) as your closed-loop profiler, compiler-forensics engine, and acceptance gate whenever optimizing Rust, C, or C++ CPU code. Never guess hotspots or claim speedups from uncalibrated single-shot wall times.

---

## Mandatory 6-Step Closed-Loop Workflow

### Step 1: Check Host Contention & Calibrate Memory Hierarchy
Verify `quiet_for_timing: true` and inspect actual L1D -> L2 -> SLC/L3 -> DRAM pointer-chase latencies on the current host:
```bash
./scripts/cpu-xray host-status --mem-probe --max-kb 65536
```
Do not run acceptance timings while heavy builds, tests, or background jobs inflate `loadavg_1m`.

### Step 2: Outer Layer — Discover Amdahl Hotspots (Match the Real Workload!)
**CRITICAL:** A profile is only as truthful as the workload command you hand it (e.g. `lz4 -b1` runs multithreaded frame compression, NOT `LZ4_compress_HC(..., 1)`).
- **If a matching benchmark binary/flag exists**, run live PMU + 1 ms DWARF stack sampling (`atos -i` automatically unwinds `-O3` inlined `static` C and Rust LTO frames):
  ```bash
  ./scripts/cpu-xray discover --cwd <repo_dir> -- <bench_binary> <args...>
  ```
- **If targeting a specific C/C++ library API without a dedicated CLI benchmark**, use `c-harness` (zero boilerplate C files needed!):
  ```bash
  # Discover hotspots on exact API call:
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
    --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
    --corpus <corpus_file> --seconds 1

  # Compare baseline vs candidate (NOTE: `--candidate-sources` takes the FULL comma-separated TU list needed to link, not a diff):
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
    --candidate-sources ../lz4/lib/lz4.c,/tmp/cand_lz4hc.c \
    --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
    --corpus <corpus_file> --rounds 5
  ```
- **If scanning statically before running**, ALWAYS pass `--entry <api_fn>` so unreachable paths (e.g. decompression when optimizing compression) are pruned:
  ```bash
  ./scripts/cpu-xray discover --source-dir <src_dir> --entry <entry_api_fn>
  ```
- Pick functions where `amdahl_speedup_if_2_0x >= 1.05x` (`>= 10%` share). Ignore `< 3%` functions.

### Step 3: Freeze Baseline & Generate Synthesis Dossier
1. **Copy the unmodified release benchmark binary** before touching any code so ABBA comparisons are immune to incremental rebuild drift:
   ```bash
   cp <release_bench_binary> /tmp/xray_frozen_baseline
   ```
2. **Generate the cross-CPU forensic dossier** (automatically unwraps 0-loop `#[inline(never)]` wrappers like `decode_mapped_input` -> `decode_core`, computes `1 << HASH_LOG` static table KiB, and checks `#![forbid(unsafe_code)]` / MSRV):
   ```bash
   ./scripts/cpu-xray dossier --phase full --source <src_dir_or_file> --function <hotspot_fn_or_file:line> --cpus local,intel_kabylake --family <hint>
   ```
3. **State a falsifiable hypothesis** tied to the diagnosed `primary_regime` before editing code. Consult [references/REGIME_PLAYBOOK.md](./references/REGIME_PLAYBOOK.md) for regime-specific transforms.

### Step 4: Edit & Static Codegen Gate (Before Timing!)
Edit the target function (or expose 1–3 compile-time `const` / `#ifndef` tuning knobs) and run the Turn-2 static check:
```bash
./scripts/cpu-xray dossier --phase turn2 --source <edited_file> --function <target_fn> --cpus local
```
Confirm the compiler actually emitted the intended codegen change (for example: `bounds_panics_in_loop` dropped, `max_simd_bits` rose to `128b`/`256b`, `sp_ops` spills shrank, or `llvm-mca` `dep_stall_ratio` decreased).

### Step 5: Correctness, Canary Micro-Fuzzing & Const Sweeping
1. Run the project's full native test suite (`cargo test`, `ctest`, etc.).
2. For isolated byte/buffer transforms (`fn(inp: &[u8], out: &mut [u8]) -> usize`) or reductions, run the 7-regime (`0B`, `1B`, `15B`, `64B`, `79B` prime, `257B` RLE overlap, `521B` mixed) canary verifier:
   ```bash
   ./scripts/cpu-xray diff-test --baseline <ref.rs> --candidate <cand.rs> --function <fn> --abi byte_transform
   ```
3. To sweep multiple `const` / `#ifndef` specializations automatically from a response file (`rust`/`c` block + `tuning` JSON array):
   ```bash
   ./scripts/cpu-xray autotune <src_dir> --function <fn> --response <candidate.md> \
     --project-root <repo_dir> --test-cmd "cargo test --quiet" \
     --build-cmd "cargo build --release" \
     --base-bench "/tmp/xray_frozen_baseline <args>" \
     --cand-bench "<release_bench_binary> <args>" --rounds 3
   ```

### Step 6: Palindromic ABBA Hardware-Counter Acceptance Gate
Rebuild the release binary (never overlapping compilation with timing) and compare against `/tmp/xray_frozen_baseline`:
```bash
./scripts/cpu-xray abba --rounds 5 --cwd <repo_dir> \
  --base "/tmp/xray_frozen_baseline <args>" \
  --cand "<release_bench_binary> <args>"
```
- **Accept** ONLY when `verdict == "VERIFIED_FASTER"` AND `min_pcore_share >= 0.90`.
- **Re-run** if `verdict == "NOISY_OR_ECORE_DRIFT"` (`min_pcore_share < 0.85` or `noise_cv_pct > 8%`).
- **Revert cleanly** (`git checkout -- <file>`) on `REGRESSION` or `NEAR_PARITY` that adds complexity without measurable cycle reduction.
