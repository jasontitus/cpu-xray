# CPU X-Ray (`cpu-xray` v0.2)

**Outer-Layer Hotspot & Chunk Extraction, Static LLVM-IR / ASM / `llvm-mca` Forensics, 5-Regime Multi-CPU Cache/Latency/SIMD Cost Modeling, Palindromic ABBA PMU Profiling & Canary-Guarded Differential Verification.**

Inspired by [`metal-xray`](https://github.com/jasontitus/metal-xray), `cpu-xray` bridges real-world multi-file CPU codebases (Rust crates like [`lz4r`](https://github.com/jasontitus/lz4r), C, and C++) and LLM-driven or human low-level optimization across **Apple Silicon** (`M1` – `M5` P/E cores), **x86-64** (`Intel Kaby Lake / Skylake`, `AMD Zen 4 / Zen 5`), and **Server ARM64** (`Neoverse V2`).

- **[Architecture & Live `lz4r` Walkthrough](docs/ARCHITECTURE_AND_LZ4R_WALKTHROUGH.md)** — How the outer-to-inner funnel works and live measurements on `lz4r`.
- **[LLM Harness Integration Guide](docs/LLM_HARNESS_GUIDE.md)** — End-to-end Python loop (`discover` -> `extract-chunk` -> `turn1` -> `diff-test`/`abba` -> `turn2`) and telemetry reference.
- **[Live `lz4r` Telemetry Receipt](docs/receipts/lz4r_xray_live_receipt.json)** — Machine-readable hardware counters, memory-latency ladder, and static/MCA profiles.

---

## Architecture Overview

Unlike GPU kernels (which are already isolated `kernel void` shaders with explicit `(grid, threads)` launch tuples), CPU hot paths live inside multi-thousand-line crates with thin-LTO inlining (`lto = "thin"`), generic monomorphization (`decode_core<const ...>`), stateful tables (`HcTables`), and crate-wide invariants (`#![forbid(unsafe_code)]`, MSRV).

`cpu-xray` solves this with six zero-dependency modules:

- **`hotspot.py` — Outer-Layer Hotspot Discovery & Wrapper-Unwrapping Slicer:**
  - Profiles live commands via unprivileged PMU counters + `/usr/bin/sample` 1 ms DWARF stack sampling, imports Instruments `.trace` bundles (`cpu-profile`, `CountingModeSamples`, `MetricTable`), or scans source trees statically.
  - Ranks functions by **Amdahl's Law whole-program leverage** (`exclusive %`, whole-program speedup at `1.5x` and `2.0x`, theoretical ceiling).
  - Slices a crate down to a self-contained ~80–220 line optimization chunk: automatically unwraps 0-loop `#[inline(never)]` wrappers (`decode_mapped_input` -> `decode` -> `decode_core`), resolves intra-crate `#[inline]` helpers, detects `#![forbid(unsafe_code)]` and `Cargo.toml` MSRV, and evaluates static table byte footprints (`1 << HASH_LOG` -> `1,152 KiB`).
- **`ir_asm_analyzer.py` — Compiler IR, Vectorization Remarks & `llvm-mca` Simulator:**
  - Compiles Rust crates/files (`rustc -C opt-level=3 -C remark=loop-vectorize --emit=llvm-ir,asm`) or C/C++ (`clang -O3 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize`), or disassembles symbols from existing Mach-O/ELF binaries.
  - Computes **exact CFG Dominators (`Dom(u)`)** for natural-loop detection, classifies SIMD (`128b NEON`, `256b AVX2`, `512b AVX-512`) vs. `64b` SWAR (`xor` + `ctz`) vs. scalar instructions, counts `panic_bounds_check` edges inside loops, detects `phi -> gep -> load -> phi` loop-carried pointer/cursor chains, and simulates extracted inner-loop assembly in **`llvm-mca -bottleneck-analysis`** (`dependency_stall_ratio = cycles_per_iter / block_rthroughput`).
- **`cost_model.py` — 5-Regime CPU Physics & Two-Phase LLM Prompting:**
  - Evaluates working-set residency (`L1D_RESIDENT`, `L2_RESIDENT`, `L3_OR_SLC_RESIDENT`, `DRAM_SPILL`) and classifies functions into `SERIAL_DEPENDENCY_LATENCY_BOUND`, `CACHE_OR_DRAM_LATENCY_BOUND`, `BRANCH_MISPREDICT_OR_BOUNDS_BOUND`, `SCALAR_PORT_OR_MISSED_SIMD_BOUND`, or `SIMD_OR_MEMORY_BANDWIDTH_BOUND`.
  - Emits **Turn-1 Guardrails** (~115 tokens), **Turn-2 Surgical Forensics** (~230 tokens), and **Full Multi-CPU Dossiers**.
- **`cpu_profiles.py` — Multi-ISA Microarchitectural Database & Idiom Sheets:**
  - Built-in profiles for `m1`, `m1_ultra`, `m2_max`, `m4_pro`, `m5_max`, `intel_kabylake` (`i7-8809G`), `amd_zen4`, `amd_zen5`, and `neoverse_v2`, plus Safe-Rust (`#![forbid(unsafe_code)]`) vs. `core::arch` / `<arm_neon.h>` / `<immintrin.h>` idiom sheets.
- **`native/cpu_runner.c` & `profiler.py` — Native C PMU Counter & Memory-Hierarchy Runner:**
  - Uses `waitid(P_PID, pid, &inf, WEXITED | WNOWAIT)` + `proc_pid_rusage(pid, RUSAGE_INFO_V6)` on macOS to capture exact child hardware `cycles`, `instructions`, `IPC`, `pcore_cycle_share` (detecting E-core migration), and `energy_mj` with zero root privileges.
  - Runs a prefetcher-defeating **Sattolo single-cycle pointer-chase ladder** (`16 KiB` -> `96 MiB`) measuring both `ns/load` and hardware `cycles/load`, an `MLP=1` vs. `MLP=8` parallel-chain MSHR probe, streaming read GB/s, and palindromic **ABBA** comparisons.
- **`diff_tester.py` — Canary-Guarded 7-Regime Differential Micro-Fuzzer:**
  - Verifies candidate Rust or C functions against a baseline on `empty_0b`, `tiny_1b`, `subvec_15b`, `aligned_64b`, `odd_prime_79b`, `rle_overlap_257b`, and `mixed_text_and_noise_521b` with `0xDE`/`0xEF` pre/post guard canaries and `0xA5` poison output buffers (`<250 ms`), pinpointing `CANARY_OOB_OVERWRITE`, `EMPTY_OR_SUB_VECTOR_BUG`, `ODD_TAIL_MASK_BUG`, and `OVERLAP_RLE_CORRUPTION`.
- **`autotuner.py` & `benchmarks/run_llm_optimize.py` — Headless LLM Output Parser, Crate Splicer & Specialization Sweeper:**
  - Emits Turn-1 optimization prompts (`cpu-xray prompt`) instructing an LLM to return a `rust`/`c` replacement block + a ```` ```tuning [...] ``` ```` JSON array of compile-time `const`/`#define` tuples.
  - Parses LLM replies (`<think>`-tolerant), statically compile-gates & ranks all specializations across target CPUs via `rustc`/`clang` + `llvm-mca`, runs canary parity or full-crate `--test-cmd` + palindromic ABBA (`cpu-xray autotune`), and generates Turn-2 surgical feedback.
- **`skills/cpu-xray/SKILL.md` — Installable Coding-Agent Skill:**
  - Plug-and-play agent runbook + [5-Regime Playbook](skills/cpu-xray/references/REGIME_PLAYBOOK.md) + zero-install `./scripts/cpu-xray` wrapper for Antigravity, Claude Code, and Codex (`ln -sfn $(pwd)/skills/cpu-xray ~/.agents/skills/cpu-xray`).

---

## Installation & Tests

Requires macOS or Linux with Clang (`/usr/bin/clang`) and Python 3.9+. Optional `rustc` (for Rust crate/file compilation) and Homebrew `llvm` (`/opt/homebrew/opt/llvm/bin/llvm-mca` for inner-loop port/dependency simulation). Zero external Python dependencies.

```bash
pip install -e .

# Optional: install the global coding-agent skill (works across any repo without pip install)
ln -sfn "$(pwd)/skills/cpu-xray" ~/.agents/skills/cpu-xray

# Run the self-contained unit + live integration test suite (<4s)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## CLI Quickstart (`cpu-xray`)

```bash
# 1. Inspect host CPU/cache sysctls + run live Sattolo L1D/L2/SLC/DRAM latency ladder & MLP=8 probe
cpu-xray host-status --mem-probe --max-kb 65536

# 2. Outer Layer Step 1: Profile a live workload (PMU IPC + P-core % + DWARF lines + Amdahl leverage)
cpu-xray discover --cwd ../lz4r -- ../lz4r/target/release/lz4r-bench spin ../lz4r/testdata/silesia/dickens 9 1 1

#    Or profile / ABBA-test ANY C/C++ library API expression directly with zero boilerplate (`c-harness`):
#    - Discover mode (profiles exact single-threaded API path + corpus):
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
  --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
  --corpus ../lz4r/testdata/silesia/dickens
#    - Compare mode (pass the COMPLETE comma-separated TU list needed to link the candidate in `--candidate-sources`):
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
  --candidate-sources ../lz4/lib/lz4.c,/tmp/cand_lz4hc.c \
  --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
  --corpus ../lz4r/testdata/silesia/dickens --rounds 3

#    Or scan a source tree statically restricted to an entry API's reachable call graph (`--entry`):
cpu-xray discover --source-dir ../lz4/lib --entry LZ4_compress_HC

# 3. Outer Layer Step 2: Extract a self-contained optimization chunk (unwraps thin dispatchers automatically)
cpu-xray extract-chunk ../lz4r/crates/lz4r-core/src --function decode_mapped_input

# 4. Compile to LLVM-IR + ASM, simulate inner loop in `llvm-mca`, and evaluate 5-regime CPU cost
cpu-xray analyze ../lz4r/crates/lz4r-core/src/hc.rs --function compress_hc --cpu m2_max --family lz4

# 5. Render Two-Phase LLM prompts (`turn1` guardrails, `turn2` post-attempt forensics, or `full` cross-CPU dossier)
cpu-xray dossier --phase turn1 --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max
cpu-xray dossier --phase turn2 --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max
cpu-xray dossier --phase full --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max,intel_kabylake --family lz4

# 6. Canary-guarded 7-regime differential verification + palindromic ABBA hardware-counter timing
cpu-xray diff-test --baseline ref.rs --candidate cand.rs --function xor_transform --abi byte_transform

# 7. Palindromic ABBA hardware-counter comparison between any two binaries/commands
cpu-xray abba --rounds 3 --base "./bin_v1 bench" --cand "./bin_v2 bench"

# 8. Headless LLM Prompt + Autotune Sweep (`rust`/`c` block + `tuning` JSON specializations)
cpu-xray prompt ../lz4r/crates/lz4r-core/src --function interleave8 --cpus m2_max,intel_kabylake > turn1_prompt.txt
cpu-xray autotune ../lz4r/crates/lz4r-core/src --function interleave8 --response llm_reply.md \
  --project-root ../lz4r --test-cmd "cargo test -p lz4r-core --quiet"

# 9. Full 2-Turn OpenAI/DeepInfra/Local-API Optimization Loop
python3 benchmarks/run_llm_optimize.py ../lz4r/crates/lz4r-core/src --function interleave8 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --project-root ../lz4r --test-cmd "cargo test -p lz4r-core --quiet"
```

---

## Built-In CPU Microarchitectural Profiles

| Profile ID | Aliases | ISA | Width / SIMD | Cache Hierarchy (`L1D` / `L2` / `L3 or SLC`) | MSHRs |
|---|---|---|---|---|---:|
| `m1` | `m1_mini`, `192.168.70.62` | `aarch64` | 8-wide, `4x 128b` NEON | `128 KiB` / `12 MiB` / `8 MiB` SLC | 28 |
| `m1_ultra` | `macstudio-2` | `aarch64` | 8-wide, `4x 128b` NEON | `128 KiB` / `12 MiB` / `96 MiB` SLC | 28 |
| `m2_max` | `m2`, `jason-m2` | `aarch64` | 8-wide, `4x 128b` NEON+BF16+I8MM | `128 KiB` / `16 MiB` / `48 MiB` SLC | 32 |
| `m4_pro` | `m4`, `opentestimony-mini` | `aarch64` | 10-wide, `4x 128b` NEON+SME2 | `128 KiB` / `16 MiB` / `24 MiB` SLC | 36 |
| `m5_max` | `m5` | `aarch64` | 10-wide, `4x 128b` NEON+SME2 | `128 KiB` / `16 MiB` / `64 MiB` SLC | 40 |
| `intel_kabylake` | `x86`, `nuc8i7hvk`, `skylake` | `x86_64` | 4-wide, `256b` AVX2+BMI2 | `32 KiB` / `256 KiB` / `8 MiB` L3 | 10 |
| `amd_zen4` | `zen4` | `x86_64` | 6-wide, `512b` AVX-512+VBMI2 | `32 KiB` / `1 MiB` / `32 MiB` L3 | 32 |
| `amd_zen5` | `zen5` | `x86_64` | 8-wide, `512b` AVX-512+VBMI2 | `48 KiB` / `1 MiB` / `32 MiB` L3 | 44 |
| `neoverse_v2` | `graviton4`, `grace` | `aarch64` | 8-wide, `4x 128b` NEON+SVE2 | `64 KiB` / `1 MiB` / `32 MiB` SLC | 24 |

---

## Empirical Validation Highlights (`Apple M2 Max` & `lz4r`)

- **Live M2 Max Memory-Latency Ladder (`cpu-xray host-status --mem-probe`):** Measured exact pointer-chase cliffs at **`128 KiB` L1D (`6.01 cycles` / `1.72 ns`)** -> **`16 MiB` L2 (`21.5 cycles` / `6.14 ns`, `3.58x` cliff)** -> **`48 MiB` SLC (`58.9–102.2 cycles`)** -> **DRAM (`298.1 cycles` / `87.4 ns`)**, a **`6.88x` speedup** from 8-lane MSHR parallelism at `32 MiB`, and **`65.7 GB/s`** single-core streaming read bandwidth.
- **Zero-Hint Regime Separation on `lz4r`:**
  - `hc::compress_hc` (`HcTables = 1,152 KiB`) -> **`CACHE_OR_DRAM_LATENCY_BOUND`** (`L2_RESIDENT` `~15c`/miss on M2 Max vs. **`L3_OR_SLC_RESIDENT` `~42c`/miss** spilling Intel Kaby Lake's `256 KiB` L2).
  - `block::decode_mapped_input` (unwrapped to `block::decode_core`) -> **`SERIAL_DEPENDENCY_LATENCY_BOUND`** on M2 Max (`SERIAL_CURSOR_DEPENDENCY_CHAIN`, `llvm-mca` `dep_stall = 1.66x`, live PMU `IPC = 4.794`) vs. **`CACHE_OR_DRAM_LATENCY_BOUND`** on Intel Kaby Lake (`32 KiB` L1D pressure).
  - `simd::interleave8` -> **`SIMD_OR_MEMORY_BANDWIDTH_BOUND`** (`24` NEON vector instructions, `0` loop bounds-check panics, `dep_stall = 1.07x`).

---

## License

MIT — see [LICENSE](LICENSE).
