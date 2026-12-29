# CPU X-Ray (`cpu-xray` v0.2)

**Outer-Layer Hotspot & Chunk Extraction, Static LLVM-IR / ASM / `llvm-mca` Forensics, 5-Regime Multi-CPU Cache/Latency/SIMD Cost Modeling, Palindromic ABBA PMU Profiling & Canary-Guarded Differential Verification.**

Inspired by [`metal-xray`](https://github.com/jasontitus/metal-xray), `cpu-xray` connects real workloads in Rust, C, C++, Zig, and Python to performance evidence across **Apple Silicon**, **x86-64**, and **Server ARM64**. Language support differs: Rust/C/C++ have synthetic compiler analysis; Zig uses verified release artifacts; Python supports Linux perf maps or explicitly instrumented function profiling.

- **[Architecture & Live `lz4r` Walkthrough](docs/ARCHITECTURE_AND_LZ4R_WALKTHROUGH.md)** — How the outer-to-inner funnel works and live measurements on `lz4r`.
- **[LLM Harness Integration Guide](docs/LLM_HARNESS_GUIDE.md)** — End-to-end Python loop (`discover` -> `extract-chunk` -> `turn1` -> `diff-test`/`abba` -> `turn2`) and telemetry reference.
- **[Historical `lz4r` Telemetry Receipt](docs/receipts/lz4r_xray_live_receipt.json)** — Original hardware counters, memory-latency ladder, and static/MCA profiles. Field names and modeling conclusions reflect the capture version, not current output; the receipt is not rewritten after classifier changes.
- **[Sealed Compilation Provenance & Call-Sequence Replay](docs/PROVENANCE_AND_SEQUENCE_REPLAY.md)** — `metal-xray` transfer map, contract, progress, and adversarial review disposition.
- **[Case Studies](docs/case-studies/)** — Closed-loop campaigns with receipts: [upstream `asg017/sqlite-vec` PRs](docs/case-studies/sqlite-vec-upstream/README.md) (`2.29x`–`10.25x` on real `vec0` KNN, two release-blocking bugs caught in review), [SQLite embedding similarity](docs/case-studies/sqlite-embeddings/README.md) (`7.73x` cumulative), [`zstd` 1.6.0](docs/case-studies/zstd-1.6.0/), [`lz4`, `lz4r` and `zstd` on Tiger Lake](docs/case-studies/tiger-lake-codecs/README.md) (`1.08x`–`1.29x` cycles, with every rejected attempt), [SVT-AV2 / libavm GDF](docs/case-studies/svt-av2-gdf/README.md) (AV2 encode + playback, bit-exact `1.59x` GDF kernel, ~5–6% decode; Apple Silicon and Metal sizing), and [field trials](docs/case-studies/field-trials/).
- **[ESP32 native kernel experiments](benchmarks/esp32/README.md)** — A standalone ESP-IDF project with a fused S3 PIE INT4 × INT8 dot product, a fixed-point DSP kernel, host differential tests, C3/S3 QEMU instruction traces and on-board ABBA measurements.

---

## One-Line Install + Fine-Tuned Local Optimization Stacks

- **Blog Post (Wall-Clock CPU Benchmarks & Walkthrough):** <https://blog.tiltastech.com/projects/optimizing-code-with-cpu-xray/>
- **Companion Metal GPU Post:** <https://blog.tiltastech.com/projects/optimizing-metal-kernels-with-metal-xray/>

```bash
# CLI + coding-agent skills only (zero pip dependencies):
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash

# Full 64 GB+ Mac local stack (cpu-xray + Sushi + Mistral 5 Nano 95B-A7B + our X-Ray Step-210 adapter):
# 47.5 GiB resident RAM, 41-55 tok/s on 64 GB Apple M2 Max; 5.1x Safe Rust & 9.5x-10.0x C -O2 wall-clock speedups
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-mistral

# Full 128 GB+ Mac Studio stack (cpu-xray + Sushi + DeepSeek-V4.1-Flash-1214 STQ 2.7 bpw + our X-Ray T=1 adapter):
# 75.0% (9/12) faster across C11/Rust/C++20/Zig/Python vs. 33.3% 1-try Stock DeepSeek-V4.1-Flash-1214 (Cloud FP8)
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash -s -- --with-deepseek
```

### Two-Stage Autonomous Optimization & Structured Feedback (`cpu-xray optimize`)

- **`cpu-xray optimize`**: Samples `k` candidates (`--k 8`), pre-filters with compilation + expanded prime/SIMD-boundary/unaligned canaries (and optional `--canary-cmd` for arbitrary external CLI test suites), runs full Palindromic `A-B-B-A` wall-clock + PMU benchmarks only on surviving candidates, and feeds exact Turn-2 counterexamples (`--llm-feedback`) to repair edge-case bugs.
- **Active-Window Unified-Memory Paging Guard (`IO_PAGING_CLAMPED`)**: Samples `vm_stat` swapins/decompressions strictly across the benchmarked command window and flags runs dominated by SSD paging churn.
- **Model-Agnostic Optimization Trace Export (`--emit-xray-trace`)**: Emits verified `xray.ir.v1` JSONL optimization execution traces (`ir_vault.py`) for downstream fine-tuning.
- **Published Hugging Face Adapters**:
  - [`sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi`](https://huggingface.co/sliderforthewin/Mistral-5-Nano-95B-A7B-XRay-Sushi) (`64 GB+` Macs)
  - [`sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi`](https://huggingface.co/sliderforthewin/DeepSeek-V4.1-Flash-1214-XRay-T1-Sushi) (`128 GB+` Macs or `4x H200` `vLLM` via `dsv41_loop`)

---

## Native kernel search

Compare algorithm, layout, SIMD and unrolling choices from a small C recipe.
The search enforces code and scratch budgets, screens on this host and checks
the selected binary again on held-out lengths. Try the bundled examples.

```sh
cpu-xray search s16 --out trial
cpu-xray search q4 --max-text-bytes 768 --max-scratch-bytes 0 --out packed
cpu-xray search trial --report
```

[Recipes, evidence and optional QEMU user-mode targets](benchmarks/search/README.md)
explain how to adapt the examples. The region timing uses wall and thread CPU
clocks plus available counters. It never promotes changes or writes to a vault.

## Choosing and confirming optimizations

For native Rust/C/C++ on x86-64 and Arm, add `--robust` to an existing
`cpu-xray optimize` or `cpu-xray autotune` invocation when a false positive
would be costly. Use `autotune` with hand-written or saved variants offline.
The default keeps its cycle-ratio ranking. Both modes require the existing
parity and hardware gates. Robust mode ranks passing specializations and
rollouts by the smaller of the paired cycle and wall-time lower bounds.
In `lazy-pass` it still stops at the first qualifying rollout.

The selected code is rebuilt and retested once, without another model call.
The fresh run must pass against the same tracked inputs and return exactly
the selected code before `--apply-winner` or `--emit-xray-trace` can act.
The `confirmation` object records the screen score, code digest and fresh
hardware gate. The reported speedup comes from the repeat. A failed repeat
leaves no winner. This reduces selection bias on the supplied workload.
Use held-out workloads and the real release build to check generalization.
When reliable fixed-work hardware data are available, the repair prompt
includes the instruction ratio and IPC change. It suggests follow-up tests
when a variant retired fewer instructions but lost throughput, or added work.
The robust `screen` table reports each variant's output parity separately
from timing warnings and the score used to rank it. For `autotune --robust`,
exit status 2 means no confirmed winner. A passing output check by itself
is insufficient. The training trace identifies the measurement host when
recognized. `--cpus` controls static analysis. It cannot measure remote CPUs.
On Linux hosts without usable hardware counters, the separate
`hunt` / `iterate --evidence cpu-time` workflow remains available.

For example, [this C sweep](benchmarks/robust/variants.md) compares two
unroll widths for a byte reduction using the same baseline. Run it on a quiet
host with PMU access and a recognized local CPU.

```sh
cpu-xray doctor
cpu-xray autotune benchmarks/robust/base.c --function sum_bytes --cpus local \
    --baseline-file benchmarks/robust/base.c --abi byte_reduce --robust \
    --response benchmarks/robust/variants.md
```

For ESP32, the following commands work from a checkout with `PYTHONPATH=src`
or from the installed CLI. The report reads existing evidence offline.
The run command creates an editable IDF project if it is missing.

```sh
cpu-xray esp32 report benchmarks/esp32/results.json --max-dsp-bytes 150
cpu-xray esp32 check xray-esp32 --sweep   # host Clang and sanitizers
cpu-xray esp32 run xray-esp32 --sweep     # exported ESP-IDF + Espressif QEMU
```

[ESP32 measurements and setup](benchmarks/esp32/README.md) cover flash
cost, paired cycle measurements on boards and a PSRAM comparison.
Native CPU profiles and acceptance decisions are independent of QEMU.

## Architecture Overview

Unlike GPU kernels (which are already isolated `kernel void` shaders with explicit `(grid, threads)` launch tuples), CPU hot paths live inside multi-thousand-line crates with thin-LTO inlining (`lto = "thin"`), generic monomorphization (`decode_core<const ...>`), stateful tables (`HcTables`), and crate-wide invariants (`#![forbid(unsafe_code)]`, MSRV).

`cpu-xray` solves this with zero-dependency modules:

- **`hotspot.py` — Outer-Layer Hotspot Discovery & Source Slicer:**
  - Profiles live commands via unprivileged PMU counters + `/usr/bin/sample` 1 ms DWARF stack sampling, imports Instruments `.trace` bundles (`cpu-profile`, `CountingModeSamples`, `MetricTable`), or scans source trees statically.
  - Ranks functions by **Amdahl's Law whole-program leverage** (`exclusive %`, whole-program speedup at `1.5x` and `2.0x`, theoretical ceiling).
  - Extracts the requested source declaration, resolves intra-crate helpers, detects `#![forbid(unsafe_code)]` and `Cargo.toml` MSRV, and evaluates static table byte footprints. Wrapper targets remain wrappers; source extraction never guesses a replacement callee.
  - Counts Rust fixed-array parameters as well as struct-backed tables, including lengths such as `[u32; 1 << HASH_LOG]`. These are static size estimates, not measured hot working sets; use `--working-set-kb` when workload residency differs.
  - Live sampling accepts `--warmup-seconds` to exclude known startup; hardware counters still cover a separate whole-process execution. Amdahl estimates use exclusive work and retain system time in the denominator even when system rows are hidden.
  - Opt-in `discover --instructions` records raw Time Profiler PCs and resolves them to exact matching release-artifact instructions, object addresses after ASLR correction, and every available DWARF inline frame. Default discovery remains `/usr/bin/sample` stack sampling.
  - Static source scores and instrumented Python profiles never produce Amdahl speedup estimates. `discover --python-profile` identifies Python functions and callers using the application's interpreter. Backend provenance distinguishes `cProfile` on CPython 3.9–3.11 from thread-local stdlib `profile` on newer/other interpreters; unavailable caller-edge timings remain null.
- **`ir_asm_analyzer.py` — Compiler IR, Vectorization Remarks & `llvm-mca` Simulator:**
  - Compiles Rust crates/files (`rustc -C opt-level=3 -C remark=loop-vectorize --emit=llvm-ir,asm`) or C/C++ (`clang -O3 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize`), or disassembles symbols from existing Mach-O/ELF binaries.
  - Dossier codegen is synthetic and reports compiler/target provenance; it is not automatically the workload's release/LTO binary. Unknown symbols and unsupported targets are unavailable evidence, not zero-cost winners.
  - Rust generic identities survive source extraction, dossiers, prompts, and autotuning. An ambiguous bare name reports the emitted choices; select the exact quoted specialization, e.g. `--function 'lz4r_core::block::decode_core::<false, true, true, true, true>'`. Cargo target metadata supplies the crate name, and v0 symbols preserve const/type arguments. Uninstantiated or fully inlined functions remain unavailable; synthetic evidence does not prove release equivalence.
  - C/C++ compilation databases retain include paths, defines, and language settings, but requested `--cpu`/`--cpus` override target/architecture/CPU selectors for both preprocessing and codegen. Provenance records the original flags, removed selectors, and effective override; this is retargeted analysis, not release equivalence.
    Source/ABI options are preserved; additional machine overrides such as `-mavx512f` are rejected rather than accepted as capabilities of the requested CPU. GNU compiler databases support extraction for their native ISA using `-march`/`-mcpu`; cross-ISA extraction requires a matching compiler. LLVM IR/MCA compiler analysis still requires Clang.
  - Rust cross-ISA analysis uses an explicit target triple and compiler-reported source dependencies. Install the requested Rust target libraries first; absent libraries remain unavailable rather than silently producing host code. Persistent caching is disabled when dependency search paths leave external crate binaries untracked.
  - Computes **exact CFG Dominators (`Dom(u)`)** for natural-loop detection, classifies SIMD (`128b NEON`, `256b AVX2`, `512b AVX-512`) vs. `64b` SWAR (`xor` + `ctz`) vs. scalar instructions, resolves symbolic linear IR addresses across fixed and scalable (`@llvm.vscale` / `@llvm.stepvector`) vectors to flag column walks (fixed width, loop-invariant runtime stride, and per-row pointer arrays) without tripping on contiguous SVE loops or per-iteration variable steps (`r += r->skip` byte GEPs), detects sparse record strides, pairwise scans, nested linear searches, `panic_bounds_check` edges, and `phi -> gep -> load -> phi` loop-carried pointer/cursor chains, and simulates extracted inner-loop assembly in **`llvm-mca -bottleneck-analysis`** (`dependency_stall_ratio = cycles_per_iter / block_rthroughput`).
  - `max_simd_bits` describes the whole function; `loop_max_simd_bits` describes only IR natural loops. Prologue vectors do not establish loop vectorization. MCA reports the selected region: `cfg_cycle`, `cfg_cycle_with_calls`, `straight_line_function`, `loop_cluster_fallback`, or `straight_line_fallback`. Only call-free CFG cycles qualify as loop-cost evidence; complete straight-line functions qualify only as nonloop block costs. Fallbacks and cycles with removed calls remain diagnostic.
  - `analyze` and `dossier --phase turn2/full` accept `--sampled-profile profile.json` from `discover --instructions --json`. This selects a sample-weighted CFG cycle from the verified retained release binary, without recompiling or transplanting addresses onto synthetic assembly. SHA-256/UUID/ISA, exact PCs, function bounds, and debug identity are checked. JSON records cycle addresses, weight, and search limits. Sampled PCs do not establish branch-edge frequencies or an executed path; call-containing cycles remain unrankable. IR metrics are unavailable in this mode, and its MCA-only cycle cost is not whole-function throughput.
    x86 `LOOP`-family cycles retain their counter-updating instructions and remain unrankable. Omitting these instructions would incorrectly remove architectural state changes, not just branch costs.
    Mach-O binaries without `LC_FUNCTION_STARTS` can recover explicit concrete subprogram bounds from matching DWARF `low_pc`/`high_pc`. Bounds must be nonoverlapping and inside executable sections; inline-only DIEs, missing ends, unsupported range lists and neighboring symbols do not establish function boundaries. Reports retain bound-recovery provenance.
- **`cost_model.py` — 5-Regime CPU Physics & Two-Phase LLM Prompting:**
  - Models working-set capacity tiers (`L1D_RESIDENT`, `L2_RESIDENT`, `L3_OR_SLC_RESIDENT`, `DRAM_SPILL`) and proposes five bottleneck hypotheses. Cache latencies and branch probabilities are assumptions, not observed miss rates.
  - Emits **Turn-1 Guardrails** (~115 tokens), **Turn-2 Surgical Forensics** (~230 tokens), and **Full Multi-CPU Dossiers**.
- **`cpu_profiles.py` — Multi-ISA Microarchitectural Database & Idiom Sheets:**
  - Built-in profiles for `m1`, `m1_ultra`, `m2_max`, `m4_pro`, `m5_max`, `intel_kabylake` (`i7-8809G`), `amd_zen4` (7700X), `amd_zen5` (9700X), `neoverse_v2` (Grace), and `graviton4`, plus Safe-Rust (`#![forbid(unsafe_code)]`) vs. `core::arch` / `<arm_neon.h>` / `<immintrin.h>` idiom sheets.
- **`native/cpu_runner.c` & `profiler.py` — Native C PMU Counter & Memory-Hierarchy Runner:**
  - Uses `waitid(P_PID, pid, &inf, WEXITED | WNOWAIT)` + `proc_pid_rusage(pid, RUSAGE_INFO_V6)` on macOS to capture exact child hardware `cycles`, `instructions`, `IPC`, `pcore_cycle_share` (detecting E-core migration), and `energy_mj` with zero root privileges.
  - Runs a prefetcher-defeating **Sattolo single-cycle pointer-chase ladder** (`16 KiB` -> `96 MiB`) measuring both `ns/load` and hardware `cycles/load`, an `MLP=1` vs. `MLP=8` parallel-chain MSHR probe, streaming read GB/s, and palindromic **ABBA** comparisons.
- **`diff_tester.py` — Canary-Guarded 7-Regime Differential Micro-Fuzzer:**
  - Verifies candidate Rust or C functions against a baseline on `empty_0b`, `tiny_1b`, `subvec_15b`, `aligned_64b`, `odd_prime_79b`, `rle_overlap_257b`, and `mixed_text_and_noise_521b` with pre/post guard canaries and poison output buffers. Additional seeded cases vary size and alignment up to 131071 bytes. An explicit transform capacity limits seeded cases to small inputs. Standalone C verification requires Clang ASan and UBSan support and uses separate uninstrumented binaries for timing. Baseline failures are reported separately from candidate failures.
- **`autotuner.py` & `benchmarks/run_llm_optimize.py` — Headless LLM Output Parser, Crate Splicer & Specialization Sweeper:**
  - Emits Turn-1 optimization prompts (`cpu-xray prompt`) instructing an LLM to return a `rust`/`c` replacement block and an optional ```` ```tuning [...] ``` ```` JSON array of compile-time `const`/`#define` tuples.
  - Parses LLM replies (`<think>`-tolerant), evaluates specializations in isolated workspace copies, and uses project build/test commands when provided. Synthetic target costs are provisional diagnostics, not substitutes for production builds. Only verified acceptance produces winner code; rejected candidates remain diagnostics. Application atomically replaces the source only if its expected contents still match.
- **`compilation.py` — Sealed C/C++ Compilation Provenance:**
  - Freezes a C/C++ compilation recipe (`objects` mode for library TUs without `main`, or `executable` mode), discovers and freezes only in-tree depfile headers (plus explicit `sources`, `headers`, `link_inputs`), hashes system headers and the compiler binary/`--version`, enforces strict finite compile/link flag allowlists and sanitized environments, and verifies bit-identical double-rebuild determinism (`-fdebug-compilation-dir=.`, `-ffile-prefix-map`, `ZERO_AR_DATE=1`, Darwin `-Wl,-oso_prefix`/`-Wl,-reproducible`).
  - `prepare-candidate` rebuilds the sealed baseline first, substitutes a declared TU **or sealed header** (by basename or explicit `sealed_rel=candidate_path` mapping) inside a fresh frozen workspace, enforces the sealed GNU Make depfile closure, and checks defined entrypoint symbols via `nm` (with C++ demangling). Header substitution lets a header-inlined hot path (SIMD intrinsics, `xxhash.h`) be verified without replacing the including TU. `verify-compilation` and `verify-candidate` re-verify every frozen file, absence of untracked workspace files, artifact, recipe field, changed-file kind (`source`/`header`), and seal.
- **`sequence.py` — Reproducible C/C++ Call-Sequence Record & Replay:**
  - Records pure or stateful multi-step API call sequences using a source-level `-DCPU_XRAY_RECORD` driver hook (`trace.jsonl` + content-addressed `inputs/<sha>.bin` + sealed `sequence.json`), with embedded FIPS 180-4 SHA-256 and `diff_tester` FNV-1a-64 per-step oracles, `size_mode="ret"|"capacity"|"expr"` (`size_expr` for out-param length APIs), and 7-regime `_edge_corpora` verify-only pre-roll (`c-harness --call ... --corpus ... --record`).
  - Generates a compact table-driven driver (sub-second compile and `<8 KiB` `.text` even at 2000 steps), reconstructs state from declared handle `init`/`reset`/`destroy` expressions, tests reset policies across 2 verify passes (at both record and replay time), stages verified inputs once into a private `0700` dir for zero-SHA-dilution calibrated `iters` ABBA under sanitized env, and isolates verify evidence onto a private inherited FD (`>= 3`) with a per-run nonce and completion sentinel.
- **`bottleneck.py` — Measured Bottleneck Evidence (Linux, advisory):**
  - `hunt` runs the frozen release binary under `perf` and reports where issue slots go (retiring, bad speculation, front end, back end; Intel Ice Lake and newer), cycles stalled on L2/L3 misses, the source lines with the most mispredicted branches, SSE2 emulation of 32-bit vector multiplies in hot loops, and hot code built for baseline x86-64 on a host with AVX. Host load skews the counters. None of it feeds an acceptance gate.
- **`autopilot.py` — High-Level One-Command Autonomous Loop (`hunt`, `iterate`, `confirm`, `status`):**
  - Give it a single workload command (`cpu-xray hunt -- ./zstd -19 x.txt -o x.txt.zstd`): checks for local dynamic-library aliasing, freezes the baseline binary (+ `.dSYM`) outside the git repo (`/tmp/cpu-xray-hunts/...`), snapshots and auto-cleans created output files before/after trials (refusing destructive input-deleting or pre-existing overwritten outputs), profiles live hotspots, auto-detects the enclosing git repo & build command (including pinned `./.zig-toolchain/zig` and `-Dstrip=false` when `build.zig` declares a `strip` option so `ReleaseFast` retains DWARF), and emits an LLM-ready `turn1_brief.md`.
  - `cpu-xray iterate <session> --hypothesis "..." --rounds 5 --revert-on-reject --promote` locks the session, rebuilds via `/bin/sh -c`, rejects stale/no-op builds, verifies output/stdout parity (byte-exact by default; opt-in `--tolerance '{"stdout":{"rtol":1e-5,"max_ulp":1}}'` accepts bounded numeric drift while keeping integers/rowids and non-numeric bytes exact, and records `correctness_mode` + observed error), runs A/A-controlled palindromic hardware ABBA against the current promoted incumbent (see hardware thresholds below), refuses `--promote` when the effective build command differs from the compared binary's recipe unless `--allow-build-change` (recorded as a confound), records durable `history.json` + `turn2_brief.md` coaching, and safely restores rejected tracked edits to the last clean/promoted checkpoint (verifying unchanged git `HEAD`).
  - `cpu-xray confirm <session> --held-out "<args>" --test-cmd "<cmd>"` independently vets a promoted candidate before shipping: fresh cumulative A/A-controlled ABBA vs original frozen baseline (with 95% CI, RSS, energy), parity (byte-exact or the same opt-in `--tolerance`) + `>= 0.98x` non-regression across `--held-out` inputs, build-recipe parity (a drifted command blocks `SHIP_READY` unless re-acknowledged with `--allow-build-change`), and project/differential edge-case `--test-cmd` gates (receiving `$CPU_XRAY_BASELINE_BIN` and `$CPU_XRAY_CANDIDATE_BIN`), emitting a fail-closed `SHIP_READY` / `NEEDS_WORK` report (`confirm/confirm_brief.md`).
  - `cpu-xray report <session> --export-pr <dir>` (or `confirm ... --export-pr <dir>`) writes a read-only PR dossier: `candidate.patch` scoped to the files recorded by iteration history, and `PR_SUMMARY.md` with the verdict, ABBA/held-out/test tables, correctness mode, tolerance evidence, build-recipe status, and limitations. It refuses an existing, symlinked, or session-overlapping output directory, sanitizes absolute paths, and marks stale confirmations.
- **`skills/cpu-xray/SKILL.md` — Installable Coding-Agent Skill:**
  - [Agent runbook](skills/cpu-xray/SKILL.md) and [optimization playbook](skills/cpu-xray/references/REGIME_PLAYBOOK.md). See installation commands below.

---

## One-Line Install (CLI + Coding-Agent Skill)

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/cpu-xray/main/install.sh | bash
# Or CLI-only via uv / pip:
uv tool install git+https://github.com/jasontitus/cpu-xray.git
```

## Installation & Tests

Requires macOS or Linux with Clang (`/usr/bin/clang`) and Python 3.9+. Rust analysis requires `rustc`, Cargo for package target identity, and a v0-capable demangler (`rustfilt` or LLVM `llvm-cxxfilt`). Homebrew `llvm` also supplies `llvm-mca` for inner-loop port/dependency simulation. Zero external Python dependencies.

| Capability | macOS | Linux |
|---|---|---|
| Static Rust/C/C++ analysis, compiler diagnostics, differential parity | Supported with the required compiler/target libraries | Supported with the required compiler/target libraries |
| ABBA wall timing; memory-ladder ns/load, MLP, streaming bandwidth | Supported | Supported |
| Child PMU cycles/instructions and P-core residency | Available when the OS/hardware supplies them | `perf_event_open` cycles/instructions (inherited by all threads and descendants; hybrid `cpu_core`/`cpu_atom` summed) when a PMU is exposed; residency only on homogeneous or fully measured hybrid hosts |
| CPU time without a PMU (most VMs) | — | `task-clock` + `wait4` user/sys/RSS, reported as advisory `cpu_time_evidence` in `abba` (never acceptance) |
| Verified optimization acceptance / `--apply-winner` | Requires valid PMU/residency evidence and all acceptance gates | Same gates; passes only on hosts that expose a hardware PMU |
| Live stack sampling / exact-PC capture | Requires macOS sampling tools / Xcode | `perf record` (DWARF or frame-pointer call graphs), `perf.data` import, ELF/GNU build-id identity |
| Python function attribution | `discover --python-profile`: instrumented main-thread CPU time | Same portable mode, or CPython ≥3.12 perf maps when supported |
| Zig source / release analysis | Top-level source excerpts; matching optimized Mach-O + DWARF | Top-level source excerpts; matching optimized ELF + build-id + DWARF |
| Deterministic instruction / simulated branch & cache counts | — | `simulate` (Valgrind Cachegrind); diagnostic only, no AVX-512 |

Energy and unavailable memory-probe cycle latencies are nullable: unavailable telemetry is not a measured zero. Wall-time memory latency remains usable without PMU cycles. A CPU profile is a static model, not a promise that the host exposes counters. Unknown CPU names are errors; use a listed ID or explicit alias.

```bash
pip install -e .

# Optional: install the global coding-agent skill (works across any repo without pip install)
mkdir -p ~/.agents/skills
ln -sfn "$(pwd)/skills/cpu-xray" ~/.agents/skills/cpu-xray
# For Claude Code
mkdir -p ~/.claude/skills
ln -sfn "$(pwd)/skills/cpu-xray" ~/.claude/skills/cpu-xray

# Run the unit + compiler/live integration tests (runtime depends on host/tools)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

---

## CLI Quickstart (`cpu-xray`)

```bash
# 0. High-level one-command autopilot: point at any CLI command, then iterate with an LLM or by hand
cpu-xray hunt -- ./zstd -19 x.txt -o x.txt.zstd
# (Edit the #1 hotspot shown in turn1_brief.md, then validate + controlled ABBA vs incumbent + log history:)
cpu-xray iterate /tmp/cpu-xray-hunts/zstd-* --hypothesis "Unroll match loop 2x" --rounds 5 --revert-on-reject --promote
cpu-xray confirm /tmp/cpu-xray-hunts/zstd-* --held-out "-19 other.txt -o /tmp/other.zst" --test-cmd "make test"
cpu-xray status /tmp/cpu-xray-hunts/zstd-*
# Which tools and evidence tiers does this host support?
cpu-xray doctor
# Where does a short command's startup go (Python imports, dynamic loading)?
# Also lists the heaviest cross-package imports and the chain that pulls each in.
cpu-xray startup -- ./my-python-cli --help
# Heap allocation sites (Valgrind DHAT), page faults and peak RSS:
cpu-xray memory -- ./tool input.txt
# System calls (strace): waiting, unbuffered I/O, path probing
cpu-xray syscalls -- ./tool input.txt
# Rank functions in a pprof profile (Go -cpuprofile, pprof-rs), runtime/stdlib time charged to project callers:
cpu-xray pprof cpu.pprof --project .
# Read existing results (hyperfine, Google Benchmark, Criterion, pytest-benchmark, go test -bench); compare two captures:
cpu-xray import-bench before.json --compare after.json
# Feed a frozen input on stdin, and batch short runs (hunt picks a batch automatically under ~80 ms):
cpu-xray hunt --stdin corpus.txt --batch 20 -- ./wc2
# No hardware PMU (most cloud VMs): opt in to the weaker, separately named CPU-time tier
# (ACCEPTED_CPU_TIME / SHIP_READY_CPU_TIME), with adaptive rounds up to 40:
cpu-xray iterate /tmp/cpu-xray-hunts/wc2-* --hypothesis "..." --rounds 6 --max-rounds 40 --evidence cpu-time --promote
cpu-xray confirm /tmp/cpu-xray-hunts/wc2-* --rounds 6 --evidence cpu-time --held-out "small.txt"

# 1. Inspect host CPU/cache sysctls + run live Sattolo L1D/L2/SLC/DRAM latency ladder & MLP=8 probe
cpu-xray host-status --mem-probe --max-kb 65536

# 2. Outer Layer Step 1: Profile a live workload (PMU IPC + P-core % + DWARF lines + Amdahl leverage)
cpu-xray discover --cwd ../lz4r -- ../lz4r/target/release/lz4r-bench spin ../lz4r/testdata/silesia/dickens 9 1 1

#    Python on macOS or without usable perf maps: explicit instrumented diagnostic.
#    Use the application's interpreter/venv, not cpu-xray's Python.
cpu-xray discover --python-profile --python-timeout 30 --json -- .venv/bin/python script.py
#    Times target execution/imports, not interpreter/profiler setup or shutdown.
#    No native PCs, PMU attribution, or Amdahl estimates; worker threads/children
#    are excluded. Instrumentation changes cost: benchmark changes separately.

#    Zig: build optimized code with full DWARF using the project's own toolchain.
#    Keep its matching dSYM (macOS) or build-id/debug file (Linux).
cpu-xray discover --instructions --seconds 1 --json -- ./zig-out/bin/workload fixed-work > zig-profile.json
cpu-xray analyze-simd --sampled-profile zig-profile.json --source src/work.zig --function work.scan --cpu local
#    extract-chunk supports exact top-level Zig names or file:line. Imports,
#    comptime evaluation, nested/generic declarations and synthetic Zig compilation
#    are not supported. Zig prompts/autotuning/source replacement are rejected;
#    source-only excerpts are not spliceable.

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
#    - Record a pure-API call sequence (7 edge regimes + corpus) or a stateful sequence spec with `-DCPU_XRAY_RECORD`:
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
  --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
  --corpus ../lz4r/testdata/silesia/dickens --record results/lz4_seq
cpu-xray sequence-validate results/lz4_seq/trace.jsonl
#    - Replay a sealed sequence (verify only, `--control` A/A control-only, or candidate compare):
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq --control --rounds 5
#    - Unsealed compare requires the full TU list in `--candidate-sources`:
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq \
  --candidate-sources ../lz4/lib/lz4.c,/tmp/cand_lz4hc.c --rounds 5 --control

#    - Seal a C/C++ compilation recipe (`mode: "objects"` for driver-linked replay) and enforce it via `sealed_rel=path`:
cpu-xray seal-compilation recipe.json --output results/sealed_comp
cpu-xray verify-compilation results/sealed_comp/provenance.json
cpu-xray prepare-candidate results/sealed_comp/provenance.json lz4hc.c=/tmp/cand_lz4hc.c --output results/cand_proof
cpu-xray verify-candidate results/cand_proof/candidate.json
cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq \
  --candidate-sources lz4hc.c=/tmp/cand_lz4hc.c --provenance results/sealed_comp/provenance.json --rounds 5
#    Or scan a source tree statically restricted to an entry API's reachable call graph (`--entry`):
cpu-xray discover --source-dir ../lz4/lib --entry LZ4_compress_HC

# 3. Outer Layer Step 2: Extract the requested source declaration and its helper context
cpu-xray extract-chunk ../lz4r/crates/lz4r-core/src --function decode_mapped_input
# Explicit ./ and ../ file:line paths are relative to the invocation directory.
cpu-xray extract-chunk ../lz4/lib/lz4hc.c --function ../lz4/lib/lz4hc.c:789

# 4. Compile to LLVM-IR + ASM, simulate inner loop in `llvm-mca`, and evaluate 5-regime CPU cost
cpu-xray analyze ../lz4r/crates/lz4r-core/src/hc.rs --function compress_hc --cpu m2_max --family lz4

# 5. Render Two-Phase LLM prompts (`turn1` guardrails, `turn2` post-attempt forensics, or `full` cross-CPU dossier)
cpu-xray dossier --phase turn1 --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max
cpu-xray dossier --phase turn2 --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max
cpu-xray dossier --phase full --source ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max,intel_kabylake --family lz4

# Optional: use exact release samples rather than heuristic synthetic region selection.
# Keep the profiled executable and its matching debug artifact unchanged.
cpu-xray discover --instructions --seconds 2 --warmup-seconds 0.5 --json -- ./bench spin corpus.bin 4 > profile.json
cpu-xray analyze src/codec.c --function decode --sampled-profile profile.json --cpu local
cpu-xray dossier --phase full --source src/codec.c --function decode --sampled-profile profile.json --cpus local
# --sampled-profile excludes --compile-commands, --translation-unit and --cflag.
# A sampled file:line selector must match a sampled, verified DWARF frame;
# unsampled lines are unavailable, not guessed from current source.
# Unrankable sampled cycles report blocking call sites and exact known targets;
# indirect targets remain unresolved. Complete call sites are retained in JSON.

# 6. Canary-guarded 7-regime differential verification + palindromic ABBA hardware-counter timing
cpu-xray diff-test --baseline ref.rs --candidate cand.rs --function xor_transform --abi byte_transform

# 7. Palindromic ABBA hardware-counter comparison between any two binaries/commands
cpu-xray abba --fixed-work --rounds 3 --base "./bin_v1 bench" --cand "./bin_v2 bench"

# Wait for a quiet window and reject comparisons with drifting A/A controls:
cpu-xray abba --fixed-work --rounds 5 --wait-quiet-seconds 60 --control \
  --base "./bin_v1 bench" --cand "./bin_v2 bench"

# Short command reading stdin: 10 runs per sample, stop early once the corrected interval is decisive:
cpu-xray abba --fixed-work --control --rounds 6 --max-rounds 40 --batch 10 --stdin input.txt \
  --base "./bin_v1" --cand "./bin_v2"

# 8. Headless LLM Prompt + Autotune Sweep (`rust`/`c` block + `tuning` JSON specializations)
cpu-xray prompt ../lz4r/crates/lz4r-core/src --function interleave8 --cpus m2_max,intel_kabylake > turn1_prompt.txt
cpu-xray autotune ../lz4r/crates/lz4r-core/src --function interleave8 --response llm_reply.md \
  --project-root ../lz4r --test-cmd "cargo test -p lz4r-core --quiet"

# 9. Full 2-Turn OpenAI/DeepInfra/Local-API Optimization Loop
# Build the unmodified release benchmark first and freeze it outside the project.
(cd ../lz4r && cargo build --release -p lz4r-bench)
baseline_dir="$(mktemp -d)"
cp ../lz4r/target/release/lz4r-bench "$baseline_dir/base"
python3 benchmarks/run_llm_optimize.py ../lz4r/crates/lz4r-core/src \
  --function interleave8 --api-key-env DEEPINFRA_API_KEY \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --project-root ../lz4r \
  --test-cmd "cargo test -p lz4r-core --quiet" \
  --build-cmd "cargo build --release -p lz4r-bench" \
  --base-bench "$baseline_dir/base work testdata/silesia/dickens 9 20 0" \
  --cand-bench "target/release/lz4r-bench work testdata/silesia/dickens 9 20 0" \
  --fixed-work --rounds 6 --turns 2
```

### Hardware thresholds

Controlled comparisons with at least five rounds use paired Student-t intervals on log ratios.
The default for iterate, confirm and autotune is six rounds. The cycle lower bound must reach 1.02×
and the wall lower bound 1.01×. Both must also clear 1 plus the largest distance from 1
to either end of the before and after A/A intervals, across both metrics.
Resolution above 25% blocks acceptance. With `--max-rounds`, the before control grows in step
with the comparison, so extra rounds also narrow that bar; the after control gets the rounds
the comparison ended with. With `--evidence cpu-time`, a run ends as soon as its before control
rules out acceptance. Stopping early saves most on a quiet host and for clear gains. On a noisy VM a
rejected idea takes about as long as plain `--rounds 24`, which accepts real gains more often;
`confirm` has no `--max-rounds`, so use `--rounds 24` there. The quiet-host, core residency, fixed-work and
correctness gates still apply. With sequential stopping the intervals use the corrected
confidence level. The bootstrap summary remains available for diagnostics.
On macOS, detected child CPU activity invalidates process-only counters.

### Durable experiments and release diagnostics

`experiment` freezes executables, source snapshots, inputs, optional DWARF and
sampled profiles in a new bundle. Relative manifest paths resolve from the
manifest's directory. It saves verification progress, measurements and raw A/A
controls in `results.json`, including evidence subsequently rejected by integrity
checks. Such rows have `integrity_verified: false`; failed bundles never name an
accepted candidate. Executable invocation basenames are preserved.

```json
{
  "version": 1,
  "fixed_work": true,
  "rounds": 5,
  "confirmation_rounds": 5,
  "wait_quiet_seconds": 30,
  "timeout_seconds": 10,
  "baseline": {
    "binary": "baseline/bench",
    "sources": ["baseline/codec.rs", "Cargo.toml"],
    "profile": "baseline/profile.json"
  },
  "candidates": [{
    "id": "short-copy",
    "hypothesis": "A shorter disjoint copy reduces memory traffic without extra hot-path branches.",
    "binary": "candidate/bench",
    "sources": ["candidate/codec.rs", "Cargo.toml"],
    "profile": "candidate/profile.json"
  }],
  "cases": [{
    "id": "xml-fixed",
    "input": "xml-1m",
    "args": ["work", "{input}", "9", "1000", "1"],
    "verify_args": ["work", "{input}", "9", "1", "1"],
    "parity_pattern": "^work .* xxh32=[0-9a-f]+"
  }]
}
```

Add cases for other corpora, sizes and API modes. `verify_args` must run a
benchmark mode that checks output correctness itself; stdout matching is only
additional parity evidence. Without `parity_pattern`, complete stdout must match.
Commands are trusted, run directly without a shell, and must perform equal fixed
work. Use self-contained binaries or preserve their runtime libraries. `profile`
is optional; `debug_file` can instead preserve a standalone DWARF file. These
fields are mutually exclusive: a profile retains its declared DWARF, not an
unchecked replacement. Candidate and case IDs are case-insensitively unique.

```bash
cpu-xray experiment experiment.json --output results/short-copy
cpu-xray compare-release --baseline baseline/profile.json --candidate candidate/profile.json \
  --source src/codec.rs --function 'codec::decode::<true>' --cpu local
cpu-xray analyze-helpers --sampled-profile baseline/profile.json \
  --source src/codec.rs --function 'codec::decode::<true>' --cpu local
```

The matrix always uses A/A controls. A candidate must have at least one verified
gain, with both paired wall/cycle lower bounds above 1, and no case below the
0.98 nonregression floor (including interval lower bounds). Equal-case geometric
wall and cycle ratios must both exceed 1. The best eligible candidate by
equal-case geometric mean wall ratio is selected **before** a fresh
confirmation of every case. Failed confirmation never triggers selection of
another candidate. A completed matrix can legitimately have no accepted winner.
Frozen files are hash-checked around measurements; bundles are never overwritten.

ABBA JSON includes paired-round 95% uncertainty estimates when at least five
complete rounds are available. These do not replace existing single-comparison
gates and are not protection against systematic bias or multiple-candidate
selection. Matrix confirmation is independent of screening; no retry-until-pass.

Release comparison aligns verified code by inline identity rather than assuming
addresses match across builds. Stack traffic is not automatically a spill, SIMD
is not automatically a copy, and code changes are not causal speedup evidence.
Helper analysis keeps each callee's own samples separate from caller heat and
does not turn calls into a whole-loop MCA estimate.

### Evidence-driven optimization search

Instruction presence proposes a question; it does not establish a bottleneck.
Collect workload distributions and run a preregistered diagnostic probe before
promoting a hypothesis into a production candidate:

```bash
cpu-xray workload input.json --block-size 64 > workload.json
cpu-xray workload instrumented-counters.json --format telemetry > telemetry.json
cpu-xray probe probe.json --output results/probe
cpu-xray rank-hypotheses search.json > ranked.json
```

JSON workload analysis is streaming lexical evidence, not JSON validation or a
simulation of a particular parser. It distinguishes punctuation outside strings,
escapes, ASCII blocks and tails. Parser-specific structural indexes, allocations,
copies, passes, or LZ4 match lengths/search depths belong in instrumented
telemetry, collected separately from release acceptance timing.

Instrumented telemetry uses `version: 1`, `provenance` entries for `source`,
`workload` and `artifact` (each `{path, sha256}`), `counters` mapping names to
`{value, unit}`, and `histograms` mapping names to `{unit, bins: [{value, count}]}`.
Paths resolve relative to the telemetry file. Counts are nonnegative integers.
These are diagnostic observations, not inferred causal stalls.

Probe manifests declare `version: 1`, `fixed_work: true`, a `fingerprint` with
`cpu`, `platform`, `compiler` and `workload` strings, a
`hypothesis: {id, statement, family}`, and
`prediction: {metric: "cycles", direction: "decrease", threshold: 0.02}`.
The independent variable is `{name, kind, baseline, intervention}`, with kind
`code`, `setup` or `input`. `baseline` and `intervention` artifacts contain
`binary` and `sources`; cases contain `id`, `input`, `args`, `intervention_args`,
`work` and `intervention_work`. Both work objects declare
`{bytes_per_operation, operations}` and must match. Changed-input experiments
cannot compare cycles. Use at least five `rounds`; A/A controls, raw samples and
paired uncertainty are retained. Supported/refuted/inconclusive probe outcomes
are never production-optimization acceptance.

A ranking manifest contains `scope` (the four fingerprint strings), `proposals`,
and optional `telemetry`, `probes`, `history` lists of report paths.
Each proposal supplies `id`, `family`, `hypothesis` and explicit
`evidence: [{source, id, reason}]` references. For imported telemetry, `id` is its
`provenance.import.sha256`; lexical reports use `provenance.workload.sha256`.
Telemetry references also name a numeric `metric` (for example
`counters.allocations.value`) and a `minimum` threshold. Families include redundant passes,
allocation, copying, layout and algorithmic work as well as SIMD/dependencies.
For a multi-input or API-specific search, add `workload_inputs` (unique input
SHA-256 strings) to the scope. Keep `workload` as the fingerprint of the complete
API/mode/arguments/work-count/corpus description, not merely an input hash.
Wrap telemetry as `{scope: <matching scope>, report: <unchanged imported report>}`.
Membership alone cannot transfer observations between APIs. This binding is
caller-attested; it is not release-timing proof. Bare telemetry retains the
single-input form where `scope.workload` equals the input SHA-256.
History imports frozen `experiment` results; only matching fingerprints transfer.
Missing provenance remains excluded, not guessed or turned into a global blacklist.
For new experiment matrices, record `fingerprint` in the manifest.
Ranking output includes history entries and exclusion reasons, including IDs
usable in explicit history evidence references.

#### Work-normalized costs and explicit regions

Add `work: {"bytes_per_operation": 631515, "operations": 1500}` to an experiment
case, or pass `--bytes-per-operation 631515 --operations 1500 --fixed-work` to
`abba`. Reports retain sample and median cycles/byte, instructions/byte and costs
per operation. Zero-byte inputs have unavailable per-byte costs. Whole-process
numbers still include setup, verification and teardown; work counts are explicit
attestations. Normalization does not alter acceptance gates.

For separate diagnostic regions, include the installed
`cpu_xray/native/cpu_xray_region.h` in a C/C++ harness:

```c
cpu_xray_region_snapshot start = cpu_xray_region_begin();
/* Execute the fixed operation count. */
if (!cpu_xray_region_end(start, bytes_per_operation, operations, stdout)) return 1;
```

Run `cpu-xray measure-region -- ./instrumented-bench args`.
Region reports separate boundary measurements from process totals. macOS process
PMU deltas are supplied when available; other platforms supply wall time only.
Counters cover all process threads and include boundary-read overhead. These
instrumented runs are diagnostic, not a substitute for release ABBA acceptance.

#### Dependencies and measured control flow

```bash
pip install 'cpu-xray[dependencies]'
cpu-xray analyze-dependencies --sampled-profile release.json \
  --source src/kernel.cpp --function 'exact::kernel' --cpu local
llvm-profdata merge -sparse run.profraw -o run.profdata
llvm-cov export ./instrumented-bench -instr-profile=run.profdata > coverage.json
cpu-xray import-control-flow coverage.json --source ./src \
  --artifact ./instrumented-bench --workload input.json
```

Dependency analysis uses decoder metadata on verified release instructions,
including aliases, flags and supported loop-carried register dependencies.
Unknown semantics prevent complete-chain claims; memory alias dependencies and
measured latency remain unavailable. A selected CFG cycle is not an observed path.
Coverage import retains diagnostic branch/region coordinates and counts; source
and instrumented-artifact provenance do not establish release CFG correspondence.

`cpu-xray evaluate-search evaluation.json --output results/evaluation` compares
caller-declared held-out fixes/regressions with retained experiment outcomes. It
rejects ranking-history/holdout overlap and reports confirmed wins per attempted
candidate, false recommendations, escaped regressions and measured gains. Labels
are evaluation evidence, never inputs to hypothesis ranking. Their predeclaration
is caller-asserted: this command does not verify that labels preceded measurements.
The evaluation manifest has `version: 1`, `ranking_history` report paths,
`holdout: [{id, label, candidate, result}]` (`label` is `fix` or `regression`),
`recommendations` listing holdout IDs, and `search_budget: {max_candidates}`.
Every screened candidate in included result bundles needs a label;
the attempt denominator cannot omit failed candidates. Existing result bundles
must include matching fingerprint provenance.
Overlap detection includes actual input digests and declared corpus membership,
not only whole-workload fingerprints. Repeated executions retain distinct run
identities; copied results are deduplicated. Ranking reloads history bundles
rather than trusting supplied outcome summaries.

### SIMD diagnostics and recommendations

`analyze` and `dossier` classify function-wide assembly by SIMD family, fixed
register width, scalable vectors, scalar floating-point, masks and transfers.
`asm_simd_insns` counts classified vector operations, not every instruction
mentioning a vector register. Unknown instructions remain explicit.

For executed release code, capture a real workload first, then inspect its hot
SIMD instructions and available inline source:

```bash
cpu-xray discover --instructions --seconds 1 --warmup-seconds 0.5 --json \
  -- ./release-bench <workload-args> > profile.json
cpu-xray analyze-simd --sampled-profile profile.json \
  --source src/kernel.cpp --function 'exact::kernel' --cpu local
```

The SIMD report revalidates the binary and DWARF, separates static instruction
counts from sampled leaf-PC weights, and retains the whole-workload denominator.
NEON, SSE/AVX/AVX-512 and scalable-vector operand forms are recognized
conservatively; unknown opcodes and ambiguous ISA subsets are not a claim of
complete instruction-set coverage. SVE/SME vector lengths are not inferred.

Recommendations are testable hypotheses grounded in observed instruction
categories, not speedup predictions. Shuffle/mask extraction, gather/scatter,
reductions, memory traffic and narrower-vector opportunities require source
inspection and fixed-work validation. Wider vectors are not automatically faster.
Register width does not establish lane utilization, runtime feature support,
cache misses, spills, frequency throttling or all required ISA extensions.

Live profiling uses the host's actual ISA (macOS `sample`/`xctrace`, Linux
`perf`). ARM hosts can measure NEON, not AVX-512. Cross-target compiler
analysis is static only; AVX-512 execution needs compatible x86 hardware and
OS-enabled state, plus correct runtime dispatch. Hardware acceptance still
requires an exposed PMU.

To connect sampled release hotspots, decoder-backed dependencies and workload
distributions into conditional SIMD experiments:

```bash
cpu-xray review-simd --sampled-profile profile.json \
  --source src/kernel.cpp --function 'exact::kernel' --cpu local \
  --workload corpus.json --workload-format json --workload-domain json-strings
```

`--workload` is required. Its format is `json` (default, lexical input statistics)
or `telemetry` (imported instrumented observations). The domain is `bytes`
(default), `json-strings` or `json-structurals`: choosing one attests that the
input evidence applies to the target; it does **not** verify runtime
correspondence, parser behavior or JSON validity. Keep telemetry separate from
release timing.

The JSON review reports provenance, conditional recommendations, blockers and
limitations; unavailable reviews exit with status 2. Recommendations cite release
addresses/sample weights, workload metrics and dependency caveats, not measured
gains. PC heat, lexical statistics and CPU models establish neither causality nor
speedup. Absence of a decoded RAW chain is not proof of independence: source-level
independence and memory-aliasing proofs are still required. Unsupported dependency
semantics remain unavailable, including EVEX and SVE; this is not complete
architecture support.

Install the optional decoder with `pip install 'cpu-xray[dependencies]'`.
Eligible experiments include scalar-loop batching, simpler short-string paths,
vector-domain shuffle/extraction changes and delayed or independent reductions.
Generic telemetry is retained for inspection, but its arbitrary counter names
and units do not automatically enable distribution-driven recommendations.

Before acceptance, test correctness against the baseline, including empty/short
inputs, vector tails, bounds, numerical semantics and runtime-dispatch parity.
Freeze artifacts, reprofile rebuilt candidates and benchmark equal fixed work on
representative inputs using controlled ABBA with A/A controls and a quiet host.
Require the existing hardware-counter/residency acceptance gates, not a static
recommendation or a wall-only result.

#### Measured recommendation limits

On Apple M2 Max, three SIMD string-scanner experiments against simdjson revision
`8ba57202f3` failed the Twitter full-DOM screening workload (1,200 fixed-work
repetitions per invocation):

| Candidate | Throughput change versus baseline |
| --- | ---: |
| Fused mask | −2.21% |
| Fused index | −2.83% |
| Narrow 8-byte path | −8.70% |

These quiet-host, A/A-controlled ABBA runs had minimum P-core residency above
98% and noise CV below 1.51%. All three candidates were rejected; no simdjson
optimization was retained and no broader-corpus confirmation was warranted.
This is evidence that plausible SIMD recommendations can regress, not evidence
that the search is exhaustive or that SIMD cannot help.

For lz4r, the release review identified the scalar common-prefix comparison as
a conditional batching candidate. That recommendation is not a measured gain:
safe wider comparisons still require implementation, first-mismatch/tail/overlap
checks, release-codegen inspection and controlled benchmarking.

### Build-aware C/C++ extraction

Use a source translation unit, not a directory-wide guess, when extracting C or
C++ functions. The compiler evaluates includes, macros, and conditional branches
before CPU-XRay selects the target and helpers:

```bash
cpu-xray extract-chunk src/codec.c --function decode \
  --compile-commands build/compile_commands.json --json
cpu-xray dossier --source include/codec.h --translation-unit src/codec.c \
  --compile-commands build/compile_commands.json --function decode --cpus local
# Without a build database, select explicit synthetic preprocessing flags:
cpu-xray extract-chunk src/codec.c --function decode --cpu local \
  --cflag=-DFEATURE=1 --cflag=-UOLD_FEATURE
```

`--compile-commands` accepts a compilation database file or directory. Relative
includes and flags use the selected command's working directory; commands are
not executed through a shell. Multiple matching commands or translation units,
missing includes, and preprocessing failures are errors, not permission to use
inactive raw definitions. `extract-chunk`, `analyze`, and `dossier` expose these
options. Reports retain preprocessing/compiler provenance; without a database,
the target-specific context is synthetic, not a verified production build.

Extracted C/C++ text is preprocessed, not a verbatim replacement for the source
file. Applying candidates requires a separately verified original function span.
Ordinary conditional definitions remain editable; macro-generated or ambiguous
definitions are rejected rather than overwriting unrelated source.

### Verification and safe candidate application

`diff-test`, `c-harness`, and standalone autotuning accept `--output-capacity BYTES`.
Without it, verification and timing use the heuristic `2*input_length+4096`;
this is not a universal expansion bound. Supply the API's documented bound for
your largest input. Invalid baseline lengths, guards, or execution stop the
comparison without blaming the candidate. C and Rust use the same seven input
distributions. Exact-returned-capacity probes run only when the baseline supports
that contract; unavailable probes are reported separately from full-capacity
functional parity. Canary testing is not a general memory-safety proof.

Before timing, standalone C and Rust kernels and single-call C/C++ comparisons
also check reproducible seeded inputs with varying alignment. The largest
seeded input is 131071 bytes, or 511 for transforms with explicit output capacity.
C and C++ comparisons require Clang with AddressSanitizer and UndefinedBehaviorSanitizer
for separate verification builds. Timings use the original optimized binaries.
Sealed builds retain their exact flags and skip sanitizer recompilation.

Project autotuning evaluates temporary workspace copies rather than writing
candidates into the original source tree. Freeze the baseline executable outside
the candidate build tree. `--apply-winner` requires verified acceptance and checks
the evaluated source and dependency snapshots before an atomic replacement, preserving mode and unrelated line endings. Candidate timing requires a newly built executable, not a stale artifact surviving a no-op build.
Recognized generated objects and cached CMake build directories are not copied.
CMake build commands must configure a clean build; in-source CMake caches are rejected.
Rust extraction rejects ambiguous names; select `file:line` to disambiguate.
Explicit wrapper targets remain wrappers rather than being redirected to guessed callees.
The final check is not an OS compare-and-swap against arbitrary concurrent writers;
avoid simultaneous edits during application. Build/test commands execute with your
permissions: workspace copying is not a security sandbox.

Expected CLI input/environment errors return status 2 with a concise error.
Unavailable `analyze` codegen retains its JSON evidence but also returns 2.
Requested host/probe failures and failed benchmark execution also return 2, retaining JSON diagnostics; a successful but noisy or wall-only measurement is distinct from an execution failure.
Discovery's `--include-system` applies only to default live stack sampling;
`--table` applies only to aggregate saved-trace import.

### Sealed compilation provenance and call-sequence replay

`seal-compilation` freezes an explicit C/C++ compilation recipe (`mode: "objects"` by default for library TUs without `main()`, or `mode: "executable"`), runs `-M` depfile discovery on `source_root` so only actually included in-tree headers (plus explicit `sources`, `headers`, and `link_inputs`) are copied outside `source_root`, strips ambient toolchain/loader hijack environment variables (`DYLD_*`, `LD_*`, `CPATH`, `CCC_OVERRIDE_OPTIONS`, etc.), validates `compile_flags` and `link_flags` against strict finite allowlists (no permissive `-f` wildcards or keyword/stdlib `-D` macro hijacks), and compiles the frozen tree twice to prove bit-identical determinism before sealing `provenance.json`.

```json
{
  "version": 1,
  "mode": "objects",
  "compiler": "clang",
  "source_root": "lib",
  "sources": ["stream_codec.c"],
  "headers": ["stream_codec.h"],
  "compile_flags": ["-O3", "-g", "-std=c11"],
  "entrypoint": "stream_step"
}
```

`prepare-candidate` rebuilds the unmodified sealed baseline first, substitutes declared candidate TUs (by unique basename or explicit `sealed_rel=candidate_path` mapping, e.g. `lz4hc.c=/tmp/cand_lz4hc.c`), enforces the sealed GNU Make depfile closure (blocking unsealed external includes), checks that the candidate defines the declared `entrypoint` symbol via `nm` (with C++ demangling via `c++filt`/`llvm-cxxfilt`), re-verifies provenance against concurrent edits, and seals `candidate.json`. `verify-compilation` and `verify-candidate` re-hash every frozen file, check for untracked workspace files, verify artifacts, compiler binary/`--version`, and recipe equality.

Passing `--provenance provenance.json` (must be `mode: "objects"`) to `c-harness` (single-call or sequence mode) compiles library TUs inside a fresh frozen workspace populated strictly from the sealed tree with exact sealed flags, compiles the generated driver TU with driver-owned flags (`-O2 -g -std=gnu11`/`gnu++17` + ABI/target/validated `-D` flags, preventing strict library `-Werror`/`-W*`/`-std=c89` flags from breaking harness plumbing), enforces depfile closure on both library TUs and the driver, forwards sanitized `manifest["environment"]` to all verify and ABBA runs, requires full baseline source completeness and entrypoint invocation, and rejects `--cflag` overrides. Passing `--provenance` to `autotune` verifies target-source identity and entrypoint before and after evaluation; autotune's synthetic analysis and `--build-cmd` still execute under their own toolchains (`scope: "target_source_identity_only_not_autotune_build_recipe"`).

Call-sequence replay records fixed input buffers, return values, and per-step FNV-1a-64 + SHA-256 digests at a declared C/C++ API boundary rather than attempting process/instruction replay:

- **Pure sequences** (`c-harness sources... --call '...' [--corpus file] --record out_dir`): seeds steps 0..6 from `diff_tester._edge_corpora()` (marked `timed: false` when `--corpus` is given so `iters` times only the representative corpus) plus the bounded corpus snapshot, compiles the table-driven driver with `-DCPU_XRAY_RECORD`, writes `trace.jsonl` + content-addressed `inputs/<sha>.bin`, and seals `sequence.json`.
- **Stateful sequences** (`c-harness sources... --sequence spec.json --record out_dir`): declares handle `declaration`, `init`, `reset`, and `destroy` expressions plus `scope.reset` (`before_sample`, `before_step`, or `never` with `idempotent: true`) and `scope.coverage` (`handles`, `globals`, `threads`, `syscalls`, `io`). Outputs support `size_mode: "ret"`, `"capacity"`, or `"expr"` with `size_expr` (for return-0-means-OK APIs like `zlib`/`zstd` that report written length via a struct/out-parameter; non-empty inputs returning 0 under `size_mode: "ret"` fail closed unless `allow_empty_output: true`). Recording runs 2 passes when `reset != "never"` to catch broken resets immediately.
- **Replay and controls** (`c-harness sources... --sequence bundle_or_trace_jsonl`): `validate_sequence` verifies the seal, every input artifact, `trace.jsonl` row consistency, and any bound `compilation` provenance. `verify` runs 2 passes when `reset != "never"`, checks 32-byte guard canaries, post-pass input digests, and split input/output byte coverage over a private inherited evidence FD (`>= 3`) with a per-run nonce and completion sentinel, loading inputs via `openat(O_NOFOLLOW | O_NONBLOCK)` + SHA-256. Timed `iters` reads from a private `0700` pre-verified staging directory (skipping per-trial scalar SHA-256 so PMU ratios are undiluted, calibrated to ~200 ms per ABBA child, and re-hashed after ABBA). Without `--candidate-sources`, `--control` runs a baseline-vs-baseline `control_only` A/A check enforcing hardware PMU/residency/quiet/CV `<= 5%` and `[0.98, 1.02]` across before, main, and after phases.
- **Real-world cookbooks**: See [`docs/PROVENANCE_AND_SEQUENCE_REPLAY.md`](docs/PROVENANCE_AND_SEQUENCE_REPLAY.md#6-end-to-end-cookbooks-zstd-simdjson-and-cli-binaries) for complete `zstd`, `simdjson`, and standalone CLI binary workflows.
- **Explicit limitations**: Replay is isolated microbenchmark/correctness evidence, not production workload timing. Untracked globals, TLS, heap writes outside the declared boundary, and concurrent thread interleavings are not covered. Candidate C/C++ code runs in-process and is trusted local code, not sandboxed against deliberate cheating; SHA-256 self-seals detect accidental drift, not an attacker with write access to the sealed directory.

### Sampled PCs → release instructions → inline source

On macOS, use Xcode's `xcrun xctrace` Time Profiler plus LLVM `llvm-symbolizer` and `llvm-objdump`. Build with full optimized DWARF (for example C/C++ `-O3 -g`, or Rust release `debug = 2` without stripping), then preserve the exact release binary and matching dSYM/debug-map object files before cleaning or rebuilding. Generate a dSYM while those objects remain available. Do not substitute a synthetic dossier build or rebuilt binary: discarded or never-emitted debug information cannot be reconstructed from assembly.

```bash
# Launch the release workload directly; optionally retain the raw recording.
cpu-xray discover --instructions --seconds 2 --warmup-seconds 0.5 \
  --trace-output /tmp/workload.trace -- ./target/release/bench <workload-args>

# Re-import that capture against the exact artifact; JSON retains all evidence.
cpu-xray discover --instructions --trace /tmp/workload.trace \
  --binary ./target/release/bench --debug-file /symbols/bench.dSYM \
  --warmup-seconds 0.5 --json
```

Instruction import requires **raw Time Profiler `time-sample` data**, not just an aggregated call-tree export. Running / Timer Fired samples supply actual leaf PCs; biased `time-profile` frame addresses and caller return addresses are not exact sampled instructions. `--binary` requires `--trace --instructions`; `--trace-output` is for live `--instructions` captures only. Without `--instructions`, existing sampling and trace-import behavior is unchanged.

`--debug-file` accepts a DWARF file or `.dSYM` bundle for live or saved `--instructions` capture only. Without it, an adjacent `<binary>.dSYM` is selected when present; otherwise executable/debug-map symbolization remains available. Selected debug artifacts must match the executable and sampled image UUID/architecture. A bad or mismatched selection fails closed for DWARF, without silently falling back to executable debug information; exact assembly still comes only from the verified executable.

The report identifies the artifact by path, SHA-256, Mach-O UUID, and architecture. UUID/architecture must match the recorded image; runtime load address and the artifact's preferred `__TEXT` address determine the ASLR slide and object PC. Mismatches, missing raw PCs/tools/debug information, and PCs that do not match an instruction boundary remain explicitly unavailable rather than guessed.

Each site includes its workload sample weight and percentage, runtime/object PC, actual release instruction, small same-function instruction context, and **all supplied inline frames**, innermost to outermost, with file/line/column. The report records separate debug artifact identity and per-site symbolizer/source status. Instruction coverage is distinct from weighted innermost source coverage (known file and positive line) and multi-frame inline coverage (at least two supplied frames). Neither source nor multi-frame coverage certifies complete inline ancestry. Weight belongs to the sampled PC once, not once per inline frame; all coverage percentages retain the full workload denominator. Text shows the evidence directly; `--json` preserves all sites and frames.

For compiler-outlined helpers, the report also retains **native caller contexts**:
recorded return addresses, verified call instructions, and the caller's supplied
DWARF frames. These are separate from the sampled leaf PC and its inline chain.
Several callers of one shared helper retain separate sample weights; caller
context never creates additional instruction heat. Contextual source coverage
requires a verified call site and at least one caller frame with a known source
line. An outer caller may be known while the helper or inner inline line remains
unavailable. Missing/ambiguous unwind or call-boundary evidence stays explicit.

### Linux: perf, ELF and Cachegrind

`discover` uses `perf record` on Linux. CPU X-Ray locates a working `perf`
(`CPU_XRAY_PERF`, `PATH`, then versioned `/usr/lib/linux-tools*/perf`, because
distribution wrappers refuse unmatched kernels), samples `cycles` when the PMU
allows it and otherwise the `cpu-clock` software timer (reported as
`SAMPLING_EVENT_CPU_CLOCK`). DWARF unwinding (`--call-graph auto`, default:
`dwarf`) recovers callers in frame-pointer-less release builds; `fp` and `none`
are cheaper. Inline frames come from `llvm-symbolizer`, so hotspot rows name the
innermost inlined function and its source line.

- **Rust, C++ and Zig:** inlined toolchain-library helpers (Rust
  `core`/`alloc`/`std` under `/rustc/<commit>/library`, libstdc++/libc++
  headers, Zig `lib/std`) are charged to the project function that inlined
  them, at its call-site line, and listed as `incl. inlined …` on that row. A
  hot `<u64>::swap_bytes` therefore appears as the decoder that called it. A
  library function that was *not* inlined, or a chain made only of library
  frames, keeps its own row.
- **Python:** a CPython ≥ 3.12 target (`discover -- python3 app.py`) runs with
  perf maps (`PYTHONPERFSUPPORT=1`, the `-X perf` trampoline) and, under
  `auto`, frame-pointer unwinding, which walks through the trampolines where
  DWARF unwinding stops. Each sample is charged to the innermost *Python*
  function; the native code it was running (`(bytecode)` for the interpreter
  loop, `sre_ucs1_match` for regex, the allocator, …) is listed under
  `running:`. Native code in an extension module (a C, Cython or Rust/PyO3
  `.so`, other than the interpreter or system libraries) keeps its own row,
  with the calling Python function as its caller. Perf maps resolve
  functions and files, not lines. The
  `/tmp/perf-<pid>.map` files are removed after analysis unless
  `--trace-output` keeps the capture, which needs them to re-import.
- **Zig:** executables have no GNU build-id unless asked for
  (`exe.build_id = .fast;` in `build.zig`). Function hotspots still resolve
  source lines, with `BUILD_ID_MISSING` (the file on disk is assumed to be the
  one that ran); `--instructions` and the SIMD reports require the build-id.

```bash
# Function/line hotspots; keep perf.data for later re-import.
cpu-xray discover --seconds 3 --warmup-seconds 0.5 --trace-output /tmp/w.data -- ./bench args
cpu-xray discover --trace /tmp/w.data            # perf.data is detected by its magic
# Exact sampled instructions from the release ELF (GNU build-id verified).
cpu-xray discover --instructions --json --seconds 3 -- ./bench args > profile.json
cpu-xray analyze-simd --sampled-profile profile.json --source src/hot.c --function hot --cpu local
# Fixed-work A/B timing with CPU pinning and advisory task-clock CPU time.
cpu-xray abba --base "./base args" --cand "./cand args" --rounds 10 --fixed-work --pin-cpu 2
# Exact instruction counts plus simulated branch/cache misses per function and line.
cpu-xray simulate -- ./bench fixed-work-args
cpu-xray simulate --base "./base args" --cand "./cand args"
```

ELF images are identified by their GNU build-id (`--instructions` rejects
binaries without one). When a saved `perf.data` recorded a build-id that no
longer matches the file on disk (it was rebuilt), function hotspots keep perf
symbols for that image and report `ARTIFACT_IDENTITY_MISMATCH` instead of
attributing samples to the new build's lines. `PERF_RECORD_MMAP2` events and `PT_LOAD` segments give the load slide;
debug files are taken from `--debug-file` or `/usr/lib/debug/.build-id/`.
Instruction import refuses captures in which several processes executed the
artifact. Recognized cores (see the profile table) resolve `--cpu local` to a
microarchitecture-level model whose core count and cache sizes are overlaid from
sysfs; unknown CPUs still fail closed.

`analyze-simd` recognises two scalar shapes that SIMD or a different
algorithm usually beats:

- **Small-table lookups.** A load through `base + index` whose index was loaded
  from a byte, masked below 256, or zero-extended from a byte register: base64
  and hex coding, character classes. When the sampled code has no vector
  instructions, `simd_byte_table_lookup` proposes `pshufb`/`vpermb` (x86) or
  `tbl` (NEON) lookups. Indexing a row by a loop counter (`row[x]`) does not
  count.
- **Table recurrences.** The loaded entry is combined into the register the
  index came from (byte-at-a-time CRC, table-driven hashes).
  `simd_table_recurrence` proposes slicing-by-N or carry-less-multiply/CRC
  instructions.

Both are straight-line pattern matches, not dataflow proofs. Because timer
samples skid past slow loads, a lookup's categories attach to the next sampled
instruction within two positions.

Cachegrind counts are exact instructions but **modeled** caches and branch
predictors (no prefetchers, no TAGE-class predictor, no timing). They help on
PMU-less hosts to locate mispredict- and miss-heavy lines and to check whether a
candidate removed work; they never substitute for release timing.

**Measuring small effects on a shared VM** (lessons from optimizing zstd on a
4-vCPU KVM guest without a PMU):

- Identical binaries varied 17% in *user CPU time* run to run: contention on the
  physical host is not visible as steal time and task-clock cannot remove it.
  Back-to-back pairs (as `abba` runs them) cancel slow drift; expect roughly
  ±1.5% 95% intervals only after a few hundred pairs.
- Code placement alone moved zstd level-3 compression by ±2.7% when the same
  library was linked at a different address. A single-build A/B result smaller
  than that is not attributable to the change. Measure both link orders (or
  several builds) and compare against an A/A of the same layout procedure.
- Cachegrind's predictor overstated a branchless rewrite: simulated
  mispredicts fell 40%, but the 22% extra instructions made decoding 8%
  slower on hardware. Treat `simulate` mispredict savings as a hypothesis to
  time, and weigh them against the instruction delta.
- Pin multi-threaded workloads to a CPU *set* (`--pin-cpu 2,3`): one CPU
  serializes helper threads (zstd's async-I/O writer) and distorts timing.
- Without a PMU, `abba --control` judges its A/A runs on CPU time: a control
  passes when its paired 95% interval contains 1.0, and its half-width is
  reported as the resolution. With fewer than 5 rounds there is no interval
  and the result is `CPU_TIME_CONTROL_INCONCLUSIVE`. A claimed effect must
  clear the control's spread: a speedup whose lower bound is below
  1 + resolution is `CPU_TIME_WITHIN_CONTROL_NOISE`. The candidate is then
  measured, and `cpu_time_evidence` carries the controls. The verdict is still advisory
  (`HARDWARE_EVIDENCE_UNAVAILABLE`). When a paired interval exists it decides
  the CPU-time verdict: a large regression with a high pooled CV is reported
  as `CPU_TIME_REGRESSION`, not `CPU_TIME_NOISY`.
- Valgrind cannot run AVX-512. Toolchains that target the native CPU (Zig's
  default, `-march=native`, `target-cpu=native`) fail under `simulate` with
  SIGILL; build a second copy for `x86-64-v3` to simulate it, and time the
  native build.

Sampling identifies where execution was observed, **not causal cache-miss, branch-mispredict, or stall-event counts**. PMU counters cover a separate whole-process run, not the sampled interval. Keep the target alive through warmup plus capture; Time Profiler can stop the target at its time limit, so inspect capture/exit warnings rather than treating a saved trace as proof of successful workload completion.

---

## Built-In CPU Microarchitectural Profiles

These are **model parameters**, not measured host specifications. Profile JSON
separates sourced SKU facts from assumptions (including widths, latencies, MSHRs,
and unverified Apple SLC capacities). `amd_zen4` represents Ryzen 7 7700X
(8 cores, 5.4 GHz boost), not 7950X; `amd_zen5` represents Ryzen 7 9700X
(8 cores, 5.5 GHz boost). Grace and Graviton4 have separate platform profiles.
M5 Max uses `apple-m5` compiler identity and 18 performance-class cores
(6 super + 12 performance), not an M4 identity or invented efficiency cores.

| Profile ID | Aliases | ISA | Width / SIMD | Cache Hierarchy (`L1D` / `L2` / `L3 or SLC`) | MSHRs |
|---|---|---|---|---|---:|
| `m1` | `m1_mini`, `m1-mini.local` | `aarch64` | 8-wide, `4x 128b` NEON | `128 KiB` / `12 MiB` / `8 MiB` SLC | 28 |
| `m1_ultra` | `macstudio-2` | `aarch64` | 8-wide, `4x 128b` NEON | `128 KiB` / `12 MiB` / `96 MiB` SLC | 28 |
| `m2_max` | `m2`, `jason-m2` | `aarch64` | 8-wide, `4x 128b` NEON+BF16+I8MM | `128 KiB` / `16 MiB` / `48 MiB` SLC | 32 |
| `m4_pro` | `m4`, `opentestimony-mini` | `aarch64` | 10-wide, `4x 128b` NEON+SME2 | `128 KiB` / `16 MiB` / `24 MiB` SLC | 36 |
| `m5_max` | `m5` | `aarch64` | 10-wide, `4x 128b` NEON+SME2 | `128 KiB` / `16 MiB` / `64 MiB` SLC | 40 |
| `intel_kabylake` | `x86`, `nuc8i7hvk`, `skylake` | `x86_64` | 4-wide, `256b` AVX2+BMI2 | `32 KiB` / `256 KiB` / `8 MiB` L3 | 10 |
| `amd_zen4` | `zen4` | `x86_64` | 6-wide, `512b` AVX-512+VBMI2 | `32 KiB` / `1 MiB` / `32 MiB` L3 | 32 |
| `amd_zen5` | `zen5` | `x86_64` | 8-wide, `512b` AVX-512+VBMI2 | `48 KiB` / `1 MiB` / `32 MiB` L3 | 44 |
| `intel_sapphirerapids` | `spr`, `sapphirerapids` | `x86_64` | 6-wide, `512b` AVX-512+AMX | `48 KiB` / `2 MiB` / sysfs L3 | 16 |
| `intel_emeraldrapids` | `emr`, `emeraldrapids` | `x86_64` | 6-wide, `512b` AVX-512+AMX | `48 KiB` / `2 MiB` / sysfs L3 | 16 |
| `intel_haswell`, `intel_broadwell` | `haswell`, `broadwell` | `x86_64` | 4-wide, `256b` AVX2 | `32 KiB` / `256 KiB` / host L3 | 10 |
| `intel_skylake_client` | — | `x86_64` | 4-wide, `256b` AVX2 | `32 KiB` / `256 KiB` / host L3 | 10 |
| `intel_skylake_server` | `skx`, `cascadelake` | `x86_64` | 4-wide, `512b` AVX-512 | `32 KiB` / `1 MiB` / host L3 | 12 |
| `intel_icelake_client`, `intel_rocketlake` | `icelake`, `rocketlake` | `x86_64` | 5-wide, `512b` AVX-512 | `48 KiB` / `512 KiB` / host L3 | 12 |
| `intel_tigerlake` | `tgl`, `tigerlake`, `i7-1165g7` | `x86_64` | 5-wide, `512b` AVX-512 | `48 KiB` / `1.25 MiB` / `12 MiB` L3 | 12 |
| `intel_icelake_server` | `icx` | `x86_64` | 5-wide, `512b` AVX-512 | `48 KiB` / `1.25 MiB` / host L3 | 12 |
| `intel_alderlake`, `intel_raptorlake`, `intel_meteorlake` | same without `intel_` | `x86_64` | 6-wide P-core, `256b` AVX2 | `48 KiB` / host L2 / host L3 | 16 |
| `intel_arrowlake`, `intel_lunarlake` | same without `intel_` | `x86_64` | 8-wide P-core, `256b` AVX2 | `48 KiB` / host L2 / host L3 | 16 |
| `intel_graniterapids` | `gnr`, `graniterapids` | `x86_64` | 6-wide, `512b` AVX-512+AMX | `48 KiB` / `2 MiB` / host L3 | 16 |
| `intel_gracemont`, `intel_sierraforest` | same without `intel_` | `x86_64` | 6-wide E-core, AVX2 on `128b` pipes | `32 KiB` / host L2 / host L3 | 16 |
| `amd_zen1`, `amd_zen2` | `zen1`, `zen2`, `rome` | `x86_64` | 4-wide, AVX2 | `32 KiB` / `512 KiB` / host L3 | 22 |
| `amd_zen3` | `zen3`, `milan` | `x86_64` | 4-wide, `256b` AVX2 | `32 KiB` / `512 KiB` / host L3 | 24 |
| `arm_neoverse_n1`, `_n2`, `_v1`, `_v2` | `graviton2`, `cobalt100`, `graviton3` | `aarch64` | 4- to 8-wide, `128b` NEON | `64 KiB` / host L2 / host L3 | 20-24 |
| `arm_cortex_a72`, `arm_cortex_a76` | `rpi4`, `rpi5` | `aarch64` | 3-/4-wide, `128b` NEON | `32`/`64 KiB` / host L2 / host L3 | 6 / 20 |
| `neoverse_v2` | `grace` | `aarch64` | 8-wide, `4x 128b` NEON+SVE2 | `64 KiB` / `1 MiB` / `114 MiB` L3 | 24 |
| `graviton4` | — | `aarch64` | 8-wide, `4x 128b` NEON+SVE2 | `64 KiB` / `2 MiB` / `32 MiB` modeled SLC | 24 |

On Linux, `local` matches the exact CPUID family/model (x86) or implementer/part
(Arm) against the kernel's own tables, then reads core counts, cache sizes and
the driver-reported peak clock from sysfs. Hybrid Intel hosts use their P-core
topology. Hosts that lack the vector features a profile generates code for
(for example AVX-512 fused off or masked by a hypervisor; set
`CPU_XRAY_CPU_PROFILE` to choose another model), mixed-core Arm hosts, Zen 6, Panther Lake
and Atom cores before Gracemont remain unsupported rather than guessed.

---

## Historical Validation Highlights (`Apple M2 Max` & `lz4r`)

These observations and classifier outputs belong to the linked historical receipt.
They have not been regenerated with the current loop-scoped classifier.

- **M2 Max Memory-Latency Ladder (`cpu-xray host-status --mem-probe`):** Reported **`6.01 cycles` / `1.72 ns`** at the modeled `128 KiB` L1D boundary, **`21.5 cycles` / `6.14 ns`** near `16 MiB`, and **`58.9–102.2 cycles`** in the modeled SLC region, then **`298.1 cycles` / `87.4 ns`** at larger working sets. These timings do not independently establish an exact SLC capacity. The receipt also reports **`6.88x`** latency hiding from 8-lane parallelism at `32 MiB` and **`65.7 GB/s`** streaming read bandwidth.
- **Historical Static Regime Hypotheses on `lz4r`:**
  - `hc::compress_hc` (`HcTables = 1,152 KiB`) -> **`CACHE_OR_DRAM_LATENCY_BOUND`** (`L2_RESIDENT` `~15c`/miss on M2 Max vs. **`L3_OR_SLC_RESIDENT` `~42c`/miss** spilling Intel Kaby Lake's `256 KiB` L2).
  - `block::decode_mapped_input` (unwrapped to `block::decode_core`) -> **`SERIAL_DEPENDENCY_LATENCY_BOUND`** on M2 Max (`SERIAL_CURSOR_DEPENDENCY_CHAIN`, `llvm-mca` `dep_stall = 1.66x`, live PMU `IPC = 4.794`) vs. **`CACHE_OR_DRAM_LATENCY_BOUND`** on Intel Kaby Lake (`32 KiB` L1D pressure).
  - `simd::interleave8` -> **`SIMD_OR_MEMORY_BANDWIDTH_BOUND`** (`24` NEON vector instructions, `0` loop bounds-check panics, `dep_stall = 1.07x`).

---

## License

MIT — see [LICENSE](LICENSE).
