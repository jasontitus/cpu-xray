# CPU X-Ray Architecture & Live `lz4r` Walkthrough

## 1. How `cpu-xray` Solves the "Outer Layer" Problem for LLM CPU Optimization

In [`metal-xray`](https://github.com/jasontitus/metal-xray), every GPU kernel is already packaged as an isolated `kernel void` shader in a `.metal` file with an explicit `(grid, threads)` launch tuple.

In a real CPU codebase like [`lz4r`](https://github.com/jasontitus/lz4r) (~620 KiB of safe Rust across `block.rs`, `hc.rs`, `mid.rs`, `compress.rs`, `frame.rs`, `plane.rs`, `simd.rs`, and `matchfind.rs`), an LLM faces four outer-layer obstacles if asked to optimize directly:
1. **Where do the cycles actually go?** Whole-file or whole-crate prompting wastes context on cold code (`90%+` of lines own `<2%` of cycles).
2. **Thin-LTO & Generic Inlining Skew Symbol Profiles:** Under `lto = "thin", codegen-units = 1`, binary symbol tables often attribute `70–85%` of samples to an outer `#[inline(never)]` entry wrapper (such as `Encoder::compress_block_into` or `decode_mapped_input`), while the actual loop lives inside a generic or inlined callee (`decode_core<const ...>` or `hc::compress_hc` + `hc::search`).
3. **Hidden Data-Structure Footprints:** Knowing *how* to optimize a loop requires knowing the byte size of the tables it touches (`HcTables` = `1 << 18` `u32` + `1 << 16` `u16` = **`1,152 KiB`**) relative to each target CPU's L1D and L2 caches (`128 KiB L1D / 16 MiB L2` on Apple M2 Max vs. `32 KiB L1D / 256 KiB L2` on Intel Kaby Lake).
4. **Crate-Wide Safety & Toolchain Contracts:** Emitting `std::arch::aarch64` intrinsics inside a `#![forbid(unsafe_code)]` crate (or post-1.74 stdlib methods under `rust-version = "1.74"`) produces immediate compile failures.

### The 4-Step Closed-Loop Agent Protocol

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. DISCOVER (`cpu-xray discover`)                                          │
│    • Runs target workload under `cpu_runner` (`RUSAGE_INFO_V6` PMU: exact  │
│      cycles, instructions, IPC, P-core residency %, energy) + 1ms DWARF    │
│      stack sampling (`/usr/bin/sample`, `.trace`, or `perf`).              │
│    • Ranks functions by Amdahl's Law whole-program leverage (@1.5x, @2.0x).│
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. SLICE & UNWRAP (`cpu-xray extract-chunk`)                               │
│    • Automatically unwraps 0-loop thin dispatch/monomorphization wrappers  │
│      (`decode_mapped_input` -> `decode` -> `decode_core`) while tracking   │
│      the concrete Mach-O/ELF monomorphized symbol for IR/ASM inspection.   │
│    • Bundles target fn + `#[inline]` helpers + structs + evaluated table   │
│      footprints (`HcTables = 1152.0 KiB`) + `#![forbid(unsafe_code)]`/MSRV.│
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. MODEL & PROMPT (`cpu-xray analyze` / `cpu-xray dossier`)               │
│    • Compiles synthetic crate/file codegen with explicit provenance.     │
│      This is not automatically the workload's release/LTO artifact.     │
│    • Computes CFG/dependency evidence and heuristic-region llvm-mca.     │
│      Loop selection and cache tiers are hypotheses, not measurements.   │
│    • Generates independent supported-target evidence; unavailable       │
│      symbols/targets have no cycle estimate and cannot win tuning.      │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. VERIFY & SCORE (`cpu-xray diff-test` / `cpu-xray abba`)                 │
│    • Tests 7 canary-guarded (`0xDE`/`0xEF`) + `0xA5` poison micro-regimes  │
│      (`0B`, `1B`, `15B`, `64B`, `79B` prime, `257B` RLE overlap, `521B`).  │
│    • Runs palindromic ABBA process pairs with PMU cycle/IPC/P-core checks. │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Live Empirical Results on `Apple M2 Max` & `../lz4r`

The captures below are historical. Older dossier versions reused primary-CPU
analysis across targets and could fall back to unrelated symbols or default
working sets. They are not validation of the current static predictions;
current acceptance requires matching provenance and measured equal-work gains.

Full machine-readable telemetry is archived in [`docs/receipts/lz4r_xray_live_receipt.json`](receipts/lz4r_xray_live_receipt.json).

### 2.1 Host Memory-Hierarchy Calibration (`cpu-xray host-status --mem-probe`)

Measured via Sattolo single-cycle random pointer-chase (`64 B` cache-line nodes) + `RUSAGE_INFO_V6` hardware cycle counters on `Apple M2 Max`:

| Working Set | `ns / load` | `cycles / load` | Cache Tier & Cliff |
|---:|---:|---:|---|
| `16 – 128 KiB` | `1.72 ns` | `6.01 cyc` | **P-core L1D (`128 KiB`)** |
| `256 KiB – 8 MiB` | `6.14 – 7.08 ns` | `21.5 – 24.8 cyc` | **P-cluster L2 (`16 MiB`)** — `3.58x` cliff past `128 KiB` |
| `16 – 32 MiB` | `17.5 – 29.5 ns` | `58.9 – 102.2 cyc` | **System-Level Cache (`48 MiB` SLC)** — `2.48x` cliff |
| `64 MiB` | `87.37 ns` | `298.1 cyc` | **Unified DRAM** — `2.96x` cliff |

- **Memory-Level Parallelism (`32 MiB` SLC arena):** `1` serial chain = `32.57 ns/load` vs. `8` independent chains = **`4.74 ns/load` (`6.88x` MSHR latency hiding)**.
- **Single-Core Streaming Read Bandwidth:** **`65.66 GB/s`**.

### 2.2 Live Whole-Binary Hotspot Discovery (`lz4r-bench spin` on Silesia `dickens`)

- **HC-9 Compression (`lz4r-bench spin dickens 9 1 0`):**
  - Whole-process PMU: `4.63B` cycles, `12.32B` instructions, **`IPC = 2.660`**, `P-core = 100.0%`.
  - Top `lz4r` compression path (`Encoder::compress_block_into` + inlined `hc::compress_hc`): **`79.0%` share -> `1.563x` whole-program Amdahl speedup if `2x` faster**.
- **Block Decode (`lz4r-bench spin dickens 9 1 1`):**
  - Whole-process PMU: `5.50B` cycles, `26.36B` instructions, **`IPC = 4.794`**, `P-core = 100.0%`.
  - Top leaf symbol: `lz4r_core::block::decode_mapped_input` at DWARF **`block.rs:885`** (inside `decode_core`), automatically unwrapped by `extract-chunk` to `block::decode_core` (`block.rs:496-893`).

### 2.3 Zero-Hint Regime Classification Across Three `lz4r` Subsystems

| `lz4r` Target | Extracted Span & Invariants | Static IR + `llvm-mca` Forensics | `Apple M2 Max` Regime | `Intel i7-8809G` (`NUC8i7HVK`) Regime |
|---|---|---|---|---|
| **`hc::compress_hc`** | `hc.rs:435-615`, `#![forbid(unsafe_code)]`, `HcTables = 1,152 KiB` | `36` loops (depth `6`), `25` loop bounds-panics, `load_chain=True`, missed SIMD at `hc.rs:185` (strided early-exit) | **`CACHE_OR_DRAM_LATENCY_BOUND`** (`L2_RESIDENT`: `1,152 KiB > 128 KiB L1D`, `~15c`/miss) | **`CACHE_OR_DRAM_LATENCY_BOUND`** (`L3_RESIDENT`: `1,152 KiB > 256 KiB L2`, `~42c`/miss) |
| **`block::decode_core`** *(unwrapped from `decode_mapped_input`)* | `block.rs:496-893`, `#![forbid(unsafe_code)]`, `2 KiB` successor map | `28` loops, `79` NEON SIMD insns, `38` bounds-panics, `cursor_chain=True`, `mca dep_stall = 1.66x` | **`SERIAL_DEPENDENCY_LATENCY_BOUND`** (`L1D_RESIDENT`, serial input-cursor chain) | **`CACHE_OR_DRAM_LATENCY_BOUND`** (`32 KiB L1D` pressure from window + map) |
| **`simd::interleave8`** | `simd.rs:6-56`, `#![forbid(unsafe_code)]`, `64B` tiles | `1` loop, `24` NEON `ld1`/`ldp` SIMD insns, `0` loop bounds-panics, `mca dep_stall = 1.07x`, `mca_ipc = 3.91` | **`SIMD_OR_MEMORY_BANDWIDTH_BOUND`** (`L1D_RESIDENT`, port-balanced) | **`SIMD_OR_MEMORY_BANDWIDTH_BOUND`** (`256b` AVX2 target) |
