---
name: cpu-xray
description: >-
  Profile and diagnose CPU-intensive Rust, C, C++, Zig, and Python tools using CPU X-Ray's hardware PMU
  counters, DWARF hotspot attribution, LLVM-IR/ASM/llvm-mca compiler forensics, multi-CPU cache/SIMD cost
  modeling, canary edge-case verification, and palindromic ABBA benchmarking. Use this skill whenever the
  user asks to speed up CPU code, optimize loops or algorithms, vectorize with SIMD/NEON/AVX2/SWAR, reduce
  L1/L2 cache misses or branch mispredictions, or benchmark candidate CPU optimizations.
---

# CPU X-Ray Optimization Runbook

Use [`./scripts/cpu-xray`](./scripts/cpu-xray) as your closed-loop profiler, compiler-forensics engine, and acceptance gate. Rust/C/C++ support synthetic compiler analysis; Zig uses verified release artifacts; Python function attribution uses Linux perf maps or explicit instrumentation. Never guess hotspots or claim speedups from uncalibrated single-shot wall times.

---

## Fast Path: One-Command Autonomous Loop (`hunt` -> edit -> `iterate`)

When the user gives you a single CLI workload command (for example `zstd -19 x.txt -o x.txt.zstd`, `./target/release/tool bench data.bin`, or `./parse twitter.json`) and wants you to find the slowest code and iterate on it automatically, use the high-level autopilot workflow:

0. **Check the host (`doctor`):** `./scripts/cpu-xray doctor` reports whether hardware counters, `perf`, Valgrind and the LLVM tools are usable, and which evidence tier `iterate` can reach here. On VMs without a PMU, hotspots come from Cachegrind instruction counts (instruction share, not time share) and acceptance needs `--evidence cpu-time` (below).

1. **Intake & Profile (`hunt`):**
   ```bash
   ./scripts/cpu-xray hunt -- ./zstd -19 x.txt -o x.txt.zstd
   # Optional overrides: --output /tmp/zstd-hunt --repo ../zstd --build 'CFLAGS="-O3 -g" make -C programs -j zstd' --verify 'zstd -dc x.txt.zstd | cmp - x.txt' --instructions
   ```
   - **CLI syntax check:** Note that `zstd` needs `-o x.txt.zstd` (without `-o`, `zstd x.txt x.txt.zstd` treats both arguments as inputs). Remove any pre-existing output file before `hunt` (or pass `--output-file`), and never use input-deleting flags (`gzip` without `-k`, `zstd --rm`): `hunt` refuses destructive/in-place workloads so user inputs are never lost.
   - **Isolation & Intake:** Default sessions are created in `/tmp/cpu-xray-hunts/<exe>-<timestamp>` (never dirtying the git repo). `hunt` rejects binaries dynamically linked against in-repo `.dylib`/`.so` libraries (build statically, e.g., `make -C programs zstd-nomt` or `-DBUILD_SHARED_LIBS=OFF`), freezes the baseline binary (+ `.dSYM`), runs baseline dry-run on the frozen binary to capture PMU counters + exit/stdout/created-file SHA-256 oracles, auto-cleans created outputs before/after trials, profiles live hotspots (filtering system/unsymbolized frames), auto-detects the enclosing git repo & build command, extracts the #1 Amdahl hotspot + guardrails/forensics, and prints `<session>/turn1_brief.md`.
   - **Stripped system binary (`Repo: UNAVAILABLE`):** If the user named an installed system binary (e.g. `/opt/homebrew/bin/zstd`), locate or clone its source repo, build statically with `-O3 -g` (or Rust `debug = 2`), and re-run `hunt` on that local binary.
   - **Workload sizing:** Aim for `0.3–2.0 s` per single run (`SHORT_WORKLOAD` < 80 ms has high startup/sampling noise; `LONG_WORKLOAD` > 3 s makes 67-trial controlled ABBA slow).

2. **Edit & Verify Loop (`iterate`):**
   Read `turn1_brief.md` (and on later rounds, `iterations/iter_NNNN/turn2_brief.md`). Form **one** falsifiable hypothesis grounded in the hotspot and hardware counters (see [5-Regime Playbook](references/REGIME_PLAYBOOK.md)), edit the hot source file, then run:
   ```bash
   ./scripts/cpu-xray iterate <session_dir> \
     --hypothesis "<one-line falsifiable hypothesis>" \
     --rounds 5 --revert-on-reject --promote
   ```
   - Rebuilds via `/bin/sh -c` in the repo, rejects silent/stale no-op rebuilds, verifies exit + stdout + output-file SHA-256 parity (+ optional `--verify`, which receives `CPU_XRAY_CANDIDATE_STDOUT`) BEFORE timing, runs **A/A-controlled** palindromic hardware ABBA against the **current promoted incumbent** (so regressions over an earlier win can never be promoted!), requires `accepts_optimization` + 95% paired bootstrap `uncertainty_supports_gain` (pass `--no-control` only for fast unverified screening; screening cannot `--promote`), logs durable `history.json` + `turn2_brief.md`, and exits `0` only on confirmed hardware acceptance.
   - **Float parity:** byte-exact stdout is the default. When a legitimate reduction-order change moves printed distances by a ULP, pass `--tolerance '{"stdout":{"rtol":1e-5,"max_ulp":1}}'`. Only decimal/exponent literals are tolerant; integers (rowids/counts) and all other bytes stay exact, and the row records `correctness_mode=typed_tolerance` plus the observed error. Never combine it with `--allow-different-output`.
   - **Build-recipe parity:** `--promote` is refused when the effective `--build` command differs from the recipe that produced the compared binary; acknowledge intentionally with `--allow-build-change` (recorded as a confound in history and briefs).
   - `--revert-on-reject` restores tracked git edits back to the last clean/promoted checkpoint on failure (refuses if tracked files were dirty at `hunt` or if git `HEAD` moved).
   - If a valid algorithmic change legally alters output bytes (e.g. different valid compressed bitstream), pass `--verify "<roundtrip check>" --allow-different-output`; never waive exact output parity without a strong semantic `--verify` oracle.
   - Inspect progress anytime with `./scripts/cpu-xray status <session_dir>`.
   - **Startup-dominated commands:** when one run takes tens of milliseconds, run `./scripts/cpu-xray startup -- <cmd>` first. If imports or dynamic loading dominate, optimize those (lazy imports, fewer shared libraries) before touching the hot loop.
   - **Inputs and short runs:** `hunt --stdin FILE` freezes a read-only copy of the input in the session and feeds it to every run (commands without `--stdin` read an empty stdin). For runs under ~80 ms, `hunt` picks `--batch N` (N runs per timed sample, ≈300 ms) and stores it; override with `--batch`.
   - **Hosts without hardware counters:** pass `--rounds 6 --evidence cpu-time` (optionally `--max-rounds 40` to keep sampling until the corrected interval is decisive). This is a weaker, separately named tier: success reports `ACCEPTED_CPU_TIME` and `accepted_tier: cpu_time` (exit 0), never `ACCEPTED`. It needs both A/A controls, ≤ 2% hypervisor steal, a CPU-time paired interval whose lower bound clears both the threshold and the A/A drift, and a wall-time co-gate. Say "accepted on CPU-time evidence" when reporting such results.
   - **Instruction deltas:** without hardware counters, `iterate` also runs both binaries once under Cachegrind (`--simulate auto`, skipped when one run exceeds 2 s; `always`/`never` override) and adds instruction, branch-mispredict and D1-miss ratios plus per-function deltas to `turn2_brief.md`. Use them to explain a timing result, never as acceptance evidence.

3. **Stopping, Bottleneck Shift & Mandatory Candidate Vetting Gate (`confirm`):**
   - **Stop** after 3–5 consecutive rejections without a new microarchitectural lever, or when the remaining target hotspot has `< 10%` exclusive share.
   - **Bottleneck shift:** After a promoted win, re-profile the promoted binary (`./scripts/cpu-xray discover --instructions -- <exe> <args...>`) to see if a new function became #1 while keeping the same session (so original `baseline/<exe>` stays frozen).
   - **Vet the discovered candidate thoroughly BEFORE declaring victory (never trust single-input happy-path parity alone!):**
     1. **Write or run an adversarial differential edge-case suite** comparing `$CPU_XRAY_BASELINE_BIN` vs `$CPU_XRAY_CANDIDATE_BIN` across corner cases the tuning input doesn't exercise:
        - Empty, tiny, sub-vector, and prime/non-multiple-of-SIMD lengths (`0, 1, 3, 7, 15, 16, 17, 79`).
        - Degenerate numeric/key inputs: all-zeros, negatives, signed `-0.0`, exact tie-breaks (e.g. `1.0` ULP flips from `a * (1/b)` vs `a / b`), `NULL`/missing keys, malformed inputs/error exit codes, and batch-size remainders (`1, 2, 3, 4, 5, 7`).
     2. **Skepticism check on large (`> 2x`) or small (`< 10%`) wins:**
        - Inspect baseline vs candidate disassembly (`otool -tv` / `objdump`) and ablate against free baseline configs (default flags/PRAGMAs, `-ffast-math` if FP, `mmap`) so you understand *exactly* where every multiplier came from and never mistake a baseline handicap for a kernel win.
        - For small gains (`< 10%`), verify code-placement robustness (`-falign-loops=64` or shifted layout).
     3. **Run `cpu-xray confirm` (fail-closed `SHIP_READY` gate):**
        ```bash
        ./scripts/cpu-xray confirm <session_dir> \
          --held-out "<second unseen workload args>" \
          --test-cmd "<project unit tests>" \
          --test-cmd "<adversarial differential edge-case script using $CPU_XRAY_BASELINE_BIN and $CPU_XRAY_CANDIDATE_BIN>" \
          --rounds 5 --wait-quiet-seconds 30
        ```
        `confirm` independently re-verifies cumulative speedup vs original frozen `baseline/<exe>` (with 95% CI, RSS, and energy), verifies parity (byte-exact or the same `--tolerance`) + `>= 0.98x` non-regression on every `--held-out` workload, runs every `--test-cmd`, blocks `SHIP_READY` when the promoted build command drifted unless re-acknowledged with `--allow-build-change`, writes `<session>/confirm/confirm_brief.md`, and exits `0` only on `SHIP_READY`.

        For an upstream PR, export the evidence instead of retyping it: `./scripts/cpu-xray report <session_dir> --export-pr /tmp/pr-dossier` (or `confirm ... --export-pr`) writes `candidate.patch` (scoped to iteration history) and `PR_SUMMARY.md` (verdict, ABBA/held-out/test tables, correctness mode, recipe status, limitations) with absolute paths sanitized; it refuses an existing, symlinked, or session-overlapping directory and flags stale confirmations.

For library-only C/C++ APIs without a CLI binary, multi-corpus screening matrices, or deep instruction-level analysis, use the full 6-step workflow below.
---

## Mandatory 6-Step Closed-Loop Workflow

### Step 1: Check Host Contention & Calibrate Memory Hierarchy
Verify `quiet_for_timing: true` and inspect actual L1D -> L2 -> SLC/L3 -> DRAM pointer-chase latencies on the current host:
```bash
./scripts/cpu-xray host-status --mem-probe --max-kb 65536
```
Do not run acceptance timings while heavy builds, tests, or background jobs inflate `loadavg_1m`.
The probe measures the current host; the static cost model does not ingest these measurements automatically.
On Linux, sampling uses `perf record` (DWARF call graphs by default; `--call-graph fp|none`), `--trace <perf.data>` re-imports a capture, and `--instructions` verifies ELF GNU build-ids and PT_LOAD slides. Counters come from `perf_event_open`; when the host exposes no PMU (most VMs), `abba` reports advisory task-clock `cpu_time_evidence` and cannot pass the hardware acceptance gate. On shared VMs, run an A/A first; code placement alone can move results by a few percent, so compare both link orders before attributing a small delta to a change. Rust/C++/Zig rows fold inlined standard-library helpers into the project function that inlined them (`incl. inlined …`); for Python, run `discover -- python3 script.py` (CPython ≥ 3.12): it enables perf maps and charges samples to Python functions, listing the native code underneath (`running: …`); extension-module code (C/Cython/PyO3 `.so`) keeps its own row with the Python caller. Zig binaries need `exe.build_id = .fast;` for `--instructions`; build an `x86_64_v3` copy for `simulate`, since Valgrind cannot run AVX-512. `analyze-simd` flags scalar small-table lookups (`simd_byte_table_lookup`: pshufb/vpermb/tbl) and table recurrences such as byte-wise CRC (`simd_table_recurrence`: slicing-by-N, PCLMUL). Without a PMU, `abba --control` judges A/A runs on CPU time (they pass when the paired interval contains 1.0; under 5 rounds they are inconclusive, and an effect whose bound falls inside the A/A spread is `CPU_TIME_WITHIN_CONTROL_NOISE`) and the paired interval decides the advisory CPU-time verdict. Use `abba --pin-cpu N` (or a set such as `2,3` for workloads with helper threads) to reduce migration noise, and `simulate -- <fixed-work cmd>` (Cachegrind) for exact instruction counts and modeled branch/cache misses per line; those are model outputs, not hardware events, and Valgrind cannot run AVX-512 code. Unknown CPU names must not silently become the local host.

For Python without usable perf maps (including macOS), use `discover --python-profile --python-timeout 30 -- <application-python> script.py` (also supports `-m` and `-c`). This is a separate **instrumented main-thread CPU-time** diagnostic, not sampled native evidence: target imports/startup are included, interpreter/profiler startup and shutdown callbacks are excluded, background threads/child processes are excluded, C calls have no native instruction breakdown, and Amdahl/PMU attribution is unavailable. It runs fixed work to completion; do not pass sampling duration/warmup flags. Use the actual application interpreter/venv and benchmark candidates without instrumentation.
Inspect Python backend provenance: CPython 3.9–3.11 uses `cProfile`; newer CPython and other interpreters use thread-local stdlib `profile` to avoid interpreter-wide monitoring with a thread-local clock. The latter supplies caller counts but not caller-edge CPU times or primitive counts; those fields remain null. Relative generated-code filenames without a proven filesystem origin remain unresolved, not guessed absolute source paths.

For Zig, retain optimized project-toolchain binaries with full DWARF and matching debug artifacts. Use `discover --instructions` followed by `analyze-simd`, `analyze` or `dossier --sampled-profile`. `extract-chunk` supports unambiguous top-level function names (`file_stem.function`) and file:line, not nested/generic declarations or evaluated imports/comptime dependencies. Synthetic Zig compilation, optimization prompts, autotuning and source replacement are unsupported; source-only excerpts must not reach automatic rewriting.

### Step 2: Outer Layer — Discover Amdahl Hotspots (Match the Real Workload!)
**CRITICAL:** A profile is only as truthful as the workload command you hand it (e.g. `lz4 -b1` runs multithreaded frame compression, NOT `LZ4_compress_HC(..., 1)`).
- **If a matching benchmark binary/flag exists**, run live PMU + 1 ms DWARF stack sampling (`atos -i` automatically unwinds `-O3` inlined `static` C and Rust LTO frames):
  ```bash
  ./scripts/cpu-xray discover --cwd <repo_dir> -- <bench_binary> <args...>
  ```
  Use `--warmup-seconds <delay>` to exclude known setup from sampling, and keep the process alive for the delay plus the sampling interval. Check the sampled functions to confirm setup is excluded. Counters cover a separate whole-process run, not that interval. Do not treat sparse samples as a precise Amdahl estimate; hidden system frames remain in its denominator. Blocked or multiple-thread stacks make CPU-work leverage uncertain: Amdahl estimates are unavailable, not thread-stack percentages presented as speedup predictions.
- **For exact release instructions and inline source**, opt into raw Time Profiler sampling on macOS (requires Xcode `xcrun xctrace` and LLVM `llvm-symbolizer` / `llvm-objdump`):
  ```bash
  ./scripts/cpu-xray discover --instructions --seconds 2 --warmup-seconds 0.5 \
    --trace-output /tmp/workload.trace -- <release_bench_binary> <args...>
  ./scripts/cpu-xray discover --instructions --trace /tmp/workload.trace \
    --binary <same_release_bench_binary> --debug-file <matching.dSYM> --warmup-seconds 0.5 --json
  ```
  Preserve that optimized artifact and its matching DWARF/dSYM. Instruction import needs raw `time-sample` Running / Timer Fired leaf PCs; an aggregated call tree, biased `time-profile` address, or caller return address is not an exact sampled PC. `--binary` requires `--trace --instructions`; `--trace-output` saves live instruction captures only. Default discovery without `--instructions` remains `/usr/bin/sample`.
  Build with full optimized DWARF (C/C++ `-O3 -g`, Rust release `debug = 2` without stripping); generate and preserve the matching dSYM before cleaning debug-map objects. Missing or never-emitted debug information cannot be reconstructed from assembly. `--debug-file` selects a DWARF file or dSYM for either live or saved `--instructions`. Otherwise an adjacent `<binary>.dSYM` is selected when present, with executable/debug-map fallback only when no separate artifact is selected. UUID/architecture verification is mandatory: bad selected debug artifacts reject DWARF without silently falling back, while exact instructions still come only from the verified executable.
  Verify artifact SHA-256, Mach-O UUID/architecture, runtime load address, and ASLR-corrected object PCs. Inspect each actual release instruction and its small same-function context alongside **all available DWARF inline frames**, innermost to outermost, with file/line/column; missing debug information is not a complete chain. JSON preserves the full evidence. Reject guessed instructions or mismatched binaries; heed unavailable/coverage warnings. Weights belong once to sampled PCs, not to every inline frame, and percentages retain the full workload denominator.
  Inspect separate debug artifact identity and per-site symbolizer/source status. Weighted instruction coverage is not source availability: innermost source coverage requires a known file/positive line; multi-frame inline coverage means at least two supplied frames, never proof of complete inline ancestry. Both retain the full workload denominator.
  For compiler-outlined helpers, inspect separately labeled native caller contexts. Raw return/LR evidence must resolve to a verified call instruction in the matching image; it is not another sampled PC. Contextual coverage counts a known source line in any supplied caller frame, not recovered helper source. Shared helpers retain distinct callers/weights; never add contextual weights to leaf heat or replace missing leaf inline frames with caller frames.
  These are execution samples, **not causal cache-miss, branch-mispredict, or stall-event counts**. PMU counters are a separate whole-process execution. Keep the workload alive through warmup plus sampling, and inspect capture/exit warnings: a time-limited recording may stop the target rather than prove successful workload completion.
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
  # Record a sealed pure-API call sequence (7 edge regimes + corpus) or stateful sequence spec (`-DCPU_XRAY_RECORD`):
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c \
    --call 'LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)' \
    --corpus <corpus_file> --record results/lz4_seq
  ./scripts/cpu-xray sequence-validate results/lz4_seq/trace.jsonl
  # Verify baseline / control-only A/A (`[0.98, 1.02]` with hardware PMU gate) / unsealed candidate replay (full TU list):
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq --control --rounds 5
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq \
    --candidate-sources ../lz4/lib/lz4.c,/tmp/cand_lz4hc.c --rounds 5 --control

  # Seal a C/C++ compilation recipe (`mode: "objects"` for driver-linked replay; supports `sealed_rel=path` mapping):
  ./scripts/cpu-xray seal-compilation recipe.json --output results/sealed_comp
  ./scripts/cpu-xray verify-compilation results/sealed_comp/provenance.json
  # Candidate may replace a declared TU or a sealed header (`kind: header` in the proof):
  ./scripts/cpu-xray prepare-candidate results/sealed_comp/provenance.json lz4hc.c=/tmp/cand_lz4hc.c --output results/cand_proof
  ./scripts/cpu-xray verify-candidate results/cand_proof/candidate.json
  ./scripts/cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --sequence results/lz4_seq \
    --candidate-sources lz4hc.c=/tmp/cand_lz4hc.c --provenance results/sealed_comp/provenance.json --rounds 5
  ```
  With `--provenance results/sealed_comp/provenance.json` (`mode: "objects"`), `c-harness` (single-call or `--sequence`) compiles library TUs inside a fresh frozen workspace from the sealed tree with exact sealed flags, compiles the generated driver with driver-owned flags (so strict library `-Werror`/`-W*`/`-std=*` never break the driver), enforces depfile closure on both library and driver, forwards sanitized `manifest["environment"]` to verify and ABBA runs, requires full baseline source completeness, and rejects `--cflag` overrides. For return-0-means-OK APIs (`zlib`/`zstd`), declare `size_mode: "expr"` with `size_expr` so output bytes are actually hashed. For standalone CLI binaries (Rust/Zig/C/C++ executables like `zstd`, `rg`, `jq`, or `simdjson` CLI benchmarks), use `discover --instructions` + `experiment manifest.json` + `abba --fixed-work --control` rather than `c-harness`. Replay timings are isolated microbenchmark evidence, not production workload timing, and in-process candidate C/C++ code is trusted local code, not sandboxed.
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
2. **Generate the cross-CPU forensic dossier** (preserves the requested function/specialization, computes static table KiB, and checks `#![forbid(unsafe_code)]` / MSRV):
   ```bash
   ./scripts/cpu-xray dossier --phase full --source <src_dir_or_file> --function <hotspot_fn_or_file:line> --cpus local,intel_kabylake --family <hint>
   ```
   For Rust generics, a bare name with multiple emitted instantiations reports the available choices. Pass the exact quoted demangled identity from that list or the matching release profile, e.g. `--function 'lz4r_core::block::decode_core::<false, true, true, true, true>'`. The selector survives source extraction and all dossier phases. Cargo metadata supplies the crate name, but compilation is still synthetic; absent/uninstantiated/fully inlined specializations remain unavailable. A wrapper is never silently retargeted to a guessed callee.
   Rust symbol selection requires a v0-capable demangler (`rustfilt` or LLVM `llvm-cxxfilt`); install it if analysis reports that prerequisite unavailable. Rust `file:line` selectors are constrained by emitted function debug metadata, not just the declaration's bare name. Missing metadata remains unavailable rather than selecting a neighboring function.
   For C/C++, pass the source translation unit and, when available, `--compile-commands <build/compile_commands.json>`. For header targets or ambiguous directories also pass `--translation-unit <source.c>`. `extract-chunk`, `analyze`, and `dossier` accept repeated `--cflag=-DNAME=VALUE` / `--cflag=-UNAME` overrides. Inspect preprocessing provenance: active compiler-selected definitions are required; failed/ambiguous preprocessing must not fall back to raw inactive branches. Without a database, the reported context is synthetic for the requested target. Preprocessed text is not verbatim source; candidate application requires independently verified original function bounds and rejects ambiguous macro-generated definitions.
   Explicit `./` and `../` file:line paths resolve from the invocation directory; bare suffixes remain ambiguous when multiple files match. With a compilation database, requested CPU/ISA overrides supersede database target selectors for preprocessing and compilation. Inspect `original_flags`, `extra_cflags`, and `requested_target_overrides`; other build flags remain active, and retargeted analysis is not the original release codegen.
3. **State a falsifiable hypothesis** using the modeled `primary_regime` and workload evidence before editing code. Static table sizes, assumed cache latencies and branch probabilities are not measured bottlenecks. Unsupported CPU/symbol analysis must remain unavailable, not a tuning winner. Consult [references/REGIME_PLAYBOOK.md](./references/REGIME_PLAYBOOK.md) for candidate transforms.

### Step 4: Edit & Static Codegen Gate (Before Timing!)
Edit the target function (or expose 1–3 compile-time `const` / `#ifndef` tuning knobs) and run the Turn-2 static check:
```bash
./scripts/cpu-xray dossier --phase turn2 --source <edited_file> --function <target_fn> --cpus local
```
   Additional machine feature switches (for example `-mavx512f`) are rejected during CPU retargeting rather than silently accepted as requested-CPU capabilities. Remove these switches for requested-CPU analysis. Source/ABI options remain active. GNU compiler databases can extract on their native ISA; cross-ISA requests require a matching compiler, and LLVM IR analysis requires Clang.
Without `--sampled-profile`, treat the dossier as **synthetic codegen evidence**, not proof about the release binary: its standalone compiler invocation can differ from Cargo/LTO/features. Inspect the matching release artifact's instructions before claiming an actual codegen change. Confirm target/symbol identity and reported compiler/MCA provenance. Heuristic loop selection is not sampled hot-loop attribution. A decrease in synthetic bounds checks or spills suggests an experiment; it does not establish a speedup.
For an instruction capture saved as `profile.json` using `discover --instructions --json`, pass `--sampled-profile profile.json` to `analyze` or a `turn2`/`full` dossier. Keep its executable and DWARF artifact unchanged. This selects a sample-weighted CFG cycle from that verified release binary, not from newly compiled source. It requires the same ISA; original compiler flags and current source equivalence are not inferred. Do not combine it with compilation options. Reprofile each rebuilt candidate; never reuse baseline PCs against a different binary.
Sampled `file:line` selectors match re-resolved DWARF frames at sampled PCs, without preprocessing current source. An unsampled line is unavailable; use an exact function identity to include its other sampled lines. Explicit `./`/`../` paths resolve from the invocation directory; bare relative paths match DWARF path suffixes and must be unambiguous.
Inspect selected addresses, sample weights/coverage, and search-limit diagnostics. PC heat guides candidate cycle selection but cannot prove branch-edge frequencies or the executed path. Cycles with calls stay unrankable; unsupported CFGs or unmatched samples stay unavailable, with no heuristic fallback.
For a selected cycle containing calls, inspect the dossier's call-site addresses, instructions, and exact known target symbols; the complete list is in JSON `static_profile.compile_provenance.call_sites`. Indirect targets and missing exact symbols remain unresolved. This identifies which helper blocks MCA costing without inventing call frequencies, substituting a colder call-free cycle, or attributing the cycle's weight to its callees.
Cycles containing x86 `LOOP`-family instructions also remain unrankable: these instructions update counters, so removing them would erase data dependencies rather than merely exclude branch overhead.
Use `loop_max_simd_bits`, not function-wide `max_simd_bits`, when judging synthetic IR loop vectorization. Release-only analysis supplies no IR metrics. MCA `selection_method` must be `cfg_cycle` (synthetic) or `sampled_cfg_cycle` (verified release, MCA-only cost) before treating the result as cycle-cost evidence. Neither proves whole-function speedup.

Use `compare-release --baseline base-profile.json --candidate cand-profile.json --source <source> --function '<exact identity>' --cpu local` to inspect independently verified release-code changes. Match inline identities, not addresses across binaries. Check unmatched regions and coverage; stack-memory operations are not proven spills, and SIMD operations are not necessarily copies. Use `analyze-helpers --sampled-profile profile.json --source <source> --function '<exact identity>' --cpu local` for separate blocking-callee disassembly and its own sampled heat. Neither command infers call frequency, aggregates a whole-loop call cost, or establishes a causal bottleneck.

For SIMD-heavy workloads, run `analyze-simd --sampled-profile profile.json --source <source> --function '<exact identity>' --cpu local`. Inspect classified NEON/SSE/AVX/AVX-512 or scalable-vector instructions, scalar FP, masks and transfers separately. The report revalidates release instructions and inline frames; sampled leaf weights retain the whole-workload denominator. Static counts and PC heat are not lane utilization or causal stalls. Unknown opcodes/extension subsets remain unknown; scalable vector width is not guessed. `analyze`/`dossier` also expose static SIMD summaries and conditional recommendations. Test shuffle/mask, gather/scatter, reduction, memory-traffic and width hypotheses only when supported by the source and hot-path evidence. Wider SIMD is not automatically faster: preserve tails, numerical semantics, input bounds and runtime dispatch. An ARM host cannot measure AVX-512 execution; cross-target analysis is static, and x86 execution needs hardware plus OS state support. Keep existing platform limitations explicit.

Use `review-simd --sampled-profile profile.json --source <source> --function '<exact identity>' --cpu local --workload corpus.json --workload-format json --workload-domain json-strings` to connect verified release addresses/sample weights, decoder dependency evidence and input distributions into falsifiable conditional SIMD experiments. `--workload` is required; format is `json` (default lexical statistics) or `telemetry` (instrumented observations). Domain is `bytes` (default), `json-strings` or `json-structurals`, and is a caller attestation of association to the target, never verified runtime correspondence. Inspect provenance, blockers and limitations; an unavailable review exits 2. No decoded RAW chain does not prove independence: independently prove source-level independence and memory aliasing constraints. EVEX/SVE dependency semantics remain unavailable; instruction classification is not complete architecture support. Neither lexical statistics, PC heat nor CPU models establish causality or speedup. Require baseline correctness, empty/short-input and vector-tail/bounds parity, numerical semantics and runtime-dispatch parity, then frozen-artifact, equal-work ABBA with A/A controls on a quiet host and the existing hardware-counter/residency acceptance gates. Keep diagnostic telemetry separate from release timing and reprofile rebuilt candidates.

Before promoting instruction-level advice into a production candidate:
- Collect actual input distributions with `workload input.json`; its JSON scan is lexical evidence, not parser execution or validation. Import parser/codec-specific counters and histograms with `workload telemetry.json --format telemetry`. Measure structural-index density, ASCII/escape frequency, copies, passes, allocations or match/search distributions as appropriate. Keep instrumented observations separate from release timing.
- State competing explanations and preregister a discriminating `probe` manifest: independent variable, equal work, predicted direction and threshold. Use `rank-hypotheses` with explicit telemetry/probe/history references; unsupported hypotheses must not gain confidence from an opcode's presence. Probe support is not candidate acceptance.
- Use `analyze-dependencies` for decoder-backed release register/flag chains, not textual operand guesses. Inspect unsupported-semantics coverage and loop order. Register dependencies do not establish memory dependencies, measured latency or a causal stall.
- Import `llvm-cov export` JSON with `import-control-flow --source ... --artifact ... --workload ...` when branch/region frequencies distinguish hypotheses. Counts belong to the instrumented build; never transplant them as verified release CFG execution.
- Include case `work: {bytes_per_operation, operations}` and exact CPU/platform/compiler/workload `fingerprint` in new experiment manifests. Inspect normalized cycles/instructions per byte and operation alongside whole-process timing. `measure-region` plus `native/cpu_xray_region.h` can separate workload-defined steady-state regions from setup in diagnostic runs; keep boundary overhead and process-wide threading scope explicit.
- Consult scoped experiment history before repeating a rejected transform. Expand the search to redundant passes, allocation, copying, layout and algorithmic work when instruction substitutions fail. Do not reuse missing/mismatched provenance or make a global blacklist.
- Evaluate search quality with predeclared held-out known fixes/regressions via `evaluate-search`, excluding ranking-history overlap. The command does not verify predeclaration chronology; retain that evidence separately. Report wins per attempted candidate, false recommendations, escaped regressions and fixed search budget—not just plausible recommendations.

### Step 5: Correctness, Canary Micro-Fuzzing & Const Sweeping
1. Run the project's tests covering the changed code, its callers, and named edge cases after the final edit. Use the full native suite only when no narrower checks cover the change.
2. For isolated byte/buffer transforms (`fn(inp: &[u8], out: &mut [u8]) -> usize`) or reductions, run the 7-regime (`0B`, `1B`, `15B`, `64B`, `79B` prime, `257B` RLE overlap, `521B` mixed) canary verifier:
   ```bash
   ./scripts/cpu-xray diff-test --baseline <ref.rs> --candidate <cand.rs> --function <fn> --abi byte_transform
   ```
   Supply `--output-capacity BYTES` when the API requires more than the default `2*input_length+4096` heuristic. Inspect baseline errors and exact-capacity availability; parity plus canaries does not prove general memory safety.
3. To sweep multiple `const` / `#ifndef` specializations automatically from a response file (`rust`/`c` block + `tuning` JSON array):
   ```bash
   ./scripts/cpu-xray autotune <src_dir> --function <fn> --response <candidate.md> \
     --project-root <repo_dir> --test-cmd "cargo test --quiet" \
     --build-cmd "cargo build --release" \
     --base-bench "/tmp/xray_frozen_baseline <args>" \
     --cand-bench "<release_bench_binary> <args>" --fixed-work --rounds 3
   ```
   Project evaluation runs in isolated workspace copies. Final application checks the original source snapshot and replaces it atomically only after acceptance. Keep the frozen baseline outside candidate build outputs; build commands are trusted code, not sandboxed.
   Optional `--provenance provenance.json` verifies target-source identity and entrypoint against a sealed compilation before and after evaluation; autotune's synthetic analysis and `--build-cmd` still execute under their own toolchains (`scope: "target_source_identity_only_not_autotune_build_recipe"`).

### Step 6: Palindromic ABBA Hardware-Counter Acceptance Gate
Rebuild the release binary (never overlapping compilation with timing) and compare against `/tmp/xray_frozen_baseline`:
```bash
./scripts/cpu-xray abba --fixed-work --rounds 5 --cwd <repo_dir> \
  --base "/tmp/xray_frozen_baseline <args>" \
  --cand "<release_bench_binary> <args>"
```
- **Equal work is mandatory:** `--fixed-work` attests both commands execute the same input and fixed operation count. Never compare total cycles for duration-limited `spin` runs; faster code simply performs more work. Execute the benchmark directly, not a shell that launches a different measured child.
- **Accept** only with passing correctness, `VERIFIED_FASTER`, available hardware-counter/residency evidence, `min_pcore_share >= 0.90`, `noise_cv_pct <= 8`, and a quiet host. Wall-only results or unknown residency are not hardware verification.
- On a shared host, add `--wait-quiet-seconds 60 --control`. Waiting requires three consecutive quiet observations one second apart; native-runner setup and host probes share the wait deadline. Deadline failure returns `QUIET_WAIT_TIMEOUT` without running the workload. A/A controls run the baseline against itself before and after the candidate comparison, using the same rounds. They require PMU/residency evidence, a quiet host, P-core share >= 90%, noise CV <= 5%, and unrounded wall/cycle ratios in the inclusive range [0.98, 1.02]. Failed controls return `CONTROL_FAILED` (nonzero CLI exit); raw control samples remain in `controls`. Controls do not retry until success or establish confidence intervals. Default ABBA gates are unchanged without these options; reported wall/cycle ratios retain full precision.
- **Re-run** noisy/core-drift results under controlled conditions; do not accept a large apparent gain as an exception to noise gates.
- **Revert only your candidate edits** on regression or near-parity without meaningful benefit. Preserve unrelated work.
- **Continue the optimization loop:** one rejected candidate is not a completed optimization search. Use its counter/codegen movement to revise the hypothesis. Report explicitly when the skill fails to identify a measurable improvement; never imply that absence of one proves none exists.

- For candidate/corpus screening, use `experiment manifest.json --output <new-bundle-directory>` rather than throwaway scripts. The README documents the version-1 manifest: frozen baseline/candidates with source snapshots and optional sampled profiles/DWARF, a falsifiable hypothesis per candidate, and cases with input, fixed-work args, correctness-checking verify_args, and optional stdout parity_pattern. Include representative corpora and API modes. Files are hashed and retained, results saved after each case, and existing bundles are rejected.
- Matrix selection requires A/A-controlled hardware evidence, paired wall/cycle uncertainty bounds, no case below the 0.98 nonregression floor, positive equal-case geometric wall/cycle gains, and at least one verified gain. Select once, then confirm every case with fresh runs; failed confirmation is not permission to try the next winner. Inspect `accepted_candidate`, not just command exit status. At least five complete rounds are required; 95% paired intervals do not remove systematic bias, small-sample uncertainty, or multiple-selection bias.
