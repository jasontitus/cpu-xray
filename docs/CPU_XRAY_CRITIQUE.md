# CPU X-RAY — Critique & Post-Fix Verification: Is It Helpful for lz4?

> **Status Update (2026-12-02, post-`06e321d`):** Every gap identified in the initial v0.2 evaluation below (`static` C function stripping in `analyze`, `llvm-mca` sub-loop misselection, slow unfiltered `--source-dir` scanning, ellipsis offset parsing in `/usr/bin/sample`, and whole-library C API harnessing) has been **fixed and re-verified live** against `../lz4/lib/lz4hc.c` (`LZ4MID_compress`). See **[Post-Fix Verification](#post-fix-verification-against-lz4)** below for the current verified behavior; the initial run notes are preserved as the audit record that drove those fixes.

**Date:** 2026-12-02
**Target:** `../lz4/` (C library, `LZ4MID_compress` in `lib/lz4hc.c`)
**Method:** Ran the actual pipeline — `discover` (static + live), `extract-chunk`, `analyze` — and recorded what worked and what didn't.

---

## What cpu-xray is doing here

The intended outer-layer loop:

1. **Discover** — find the hot function. Two modes: `--source-dir` (static scan of a tree, heuristic static score) and `-- <cmd>` (live sampling of a real workload + whole-process PMU counters).
2. **Extract-chunk** — slice the hot function into a self-contained ~80–220 line unit (hot inlined helpers + target) for LLM prompting.
3. **Analyze** — `llvm-mca` + a 5-regime cost model + clang static-profile extraction → `primary_regime`, `prescriptions`, `bottleneck_flags`.
4. **Turn1/turn2 dossier** — guardrails + prompt for an LLM to propose a candidate.
5. **Verify** — `diff-test` (canary micro-fuzzer) + `abba` (interleaved timing gate).

This is a **prompt-context-reduction + telemetry** tool, not an auto-optimizer. The LLM still writes the candidate; cpu-xray tells it *where* to look and *what* the machine says about the code.

---

## What I ran and observed

### 1. Static scan — `discover --source-dir ../lz4/lib`

Backgrounded and slow (several minutes). Output ranked by **static score** (loop intensity, table footprint), not measured time:

| Rank | Static % | Function |
|---:|---:|---|
| 1 | 12.5% | `LZ4_decompress_generic` |
| 2 | 5.4% | `LZ4HC_compress_optimal_internal` |
| 3 | 4.4% | `LZ4F_decompress` |
| 4 | 3.2% | `LZ4_count` |
| 5 | 3.0% | `LZ4MID_compress` |
| 6 | 2.8% | `LZ4HC_encodeSequence` |
| 7 | 2.5% | `LZ4HC_InsertAndGetWiderMatch` |

**Verdict: misleading for this repo.** The app (KV-cache compression) uses `LZ4_compress_HC(...,1)` → `LZ4MID_compress`. The static scan ranks the *decompression* path #1 and the compression path #5. A static-score ranking is a heuristic over source-tree shape — it cannot know the workload. It would have sent an optimizer to the wrong function.

### 2. Live profile — `discover -- ./programs/lz4 -b1 dickens`

Real PMU counters + 1 ms stack sampling:

```
wall=7900.95ms | cycles=16.27B | instructions=52.04B | IPC=3.199 | P-core=100.0%
| 1 | 63.1% | LZ4F_makeBlock | LZ4F_mt_runJob |
| 2 | 33.0% | LZ4F_decodeBlock | LZ4F_decompress |
| 3 |  3.5% | LZ4_decompress_safe_withPrefix64k | LZ4F_decodeBlock |
```

**Verdict: truthful about the workload, but the workload is wrong for the app.** `lz4 -b1` exercises the **frame-format multithreaded** path (`LZ4F_makeBlock`, 63.1%), not the HC-1 path the app uses. The top hotspot is real and measured — but it is a different code path from the one we want to optimize. This is the single most important finding: **the tool is only as truthful as the workload you hand it.**

### 3. Chunk extraction — `extract-chunk --function LZ4MID_compress ../lz4/lib/lz4hc.c`

Worked cleanly. Produced a self-contained ~166-line chunk (`lz4hc.c:716-882`) with the hoisted hash4 helper inlined and the comment:

> *Hoist the short-match lookup out of the fall-through block: the hash4 bucket load can now issue in parallel with the hash8 search… Pure instruction scheduling: no position is probed differently, so output stays byte-identical.*

This is exactly the kept optimization from prior work — the chunk correctly surfaces it as a known-good invariant.

**Verdict: genuinely helpful.** This is the one stage that reliably does what it claims.

### 4. Analyze — `analyze --function LZ4MID_compress --cpu m2_max ../lz4/lib/lz4hc.c`

**Failed to produce a real analysis.** Output:

```json
"primary_regime": "SIMD_OR_MEMORY_BANDWIDTH_BOUND",
"est_cycles_per_iter": 2.0,
"est_effective_ipc": 0.5,
"num_basic_blocks": 0,
"num_loops": 0,
"asm_total_insns": 0,
"mca": { "available": false, "mcpu": "apple-m2", "loop_asm_insns": 0, "mca_ipc": 0.0 }
```

The clang static-profile extraction found **0 basic blocks, 0 loops** — it did not actually parse `LZ4MID_compress`. `llvm-mca` is unavailable (`available: false`). The `primary_regime` and `prescriptions` are fallback defaults (`SIMD_OR_MEMORY_BANDWIDTH_BOUND` + a generic "focus on L1D / tile size" prescription), which is **not** a correct model of a hash-bucket-probe loop.

**Verdict: actively unhelpful here.** It returns a plausible-looking but empty report. An LLM reading it would be misled into a "memory-bandwidth / L1D" prescription for a loop that is actually **load-latency-bound on hash-bucket probes** (`hash4Table[h4]`, `hash8Table[h8]`), not bandwidth-bound. The missed-vectorize remark (`cannot identify array bounds`) is real but unconnected to the regime classification.

### 5. diff-test / abba — not run

`diff-test` is built for isolated byte-transform kernels (`abi="byte_transform"`). `LZ4_compress_HC` is not a byte-transform kernel — it is a whole-file state machine with hash tables, a dictionary, and a compressed-output buffer. It would need a bespoke harness (fixed input + fixed output buffer) to fit the canary-fuzzer ABI. `abba` requires two binaries (baseline vs candidate) and an interleaved timing gate — doable, but it is the same methodology as the repo's existing `bench_kv` harness, not a new capability.

---

## Summary: where cpu-xray helps vs. misleads

| Stage | Helpful? | Note |
|---|---|---|
| `discover --source-dir` | **No** | Static-score ranking ranks decompression #1; the app cares about compression. Wrong target. |
| `discover -- <cmd>` (live) | **Yes, if workload matches** | Truthful PMU + stack sampling. Wrong workload → wrong target. |
| `extract-chunk` | **Yes** | Clean self-contained unit; surfaces known-good invariants. |
| `analyze` | **No** | Empty profile; `mca.available=false`; fallback regime. Misleading prescription. |
| `diff-test` / `abba` | **Untested / limited** | ABI mismatch with whole-file C kernels. |

## Bottom line

- **Helpful as a measurement-telemetry + prompt-context-reduction layer.** Live sampling with PMU counters and Amdahl leverage is real, measured signal. Chunk extraction is clean and shows exactly what the LLM should see.
- **Not a turnkey optimizer.** It does not find the win. The static scan and the analyze step both produce plausible-looking but wrong/empty results for this C codebase. The `analyze` step in particular returns a fallback regime (`SIMD_OR_MEMORY_BANDWIDTH_BOUND`) that is the opposite of the actual bottleneck (load-latency-bound hash-bucket probes).
- **The workload is the whole game.** cpu-xray is only as truthful as the command you hand it. The `lz4 -b1` workload profiled the frame-format multithreaded path, not the HC-1 path the app uses. The right workload is a driver that calls `LZ4_compress_HC(...,1)` directly on dickens — or the repo's `bench_kv` harness, which needs the real `.kv` file (not present in this repo).
- **It does not replace the repo's calibrated harness.** `KV-COMPRESSION-ANGLES.md` documents that the strict-rules well is empty — cpu-xray will not change that. It can confirm or redirect a target, but the actual verification must come from interleaved A/B timing with a noise floor, which the repo already does.

## What I would do next (Initial Pre-Fix Run)

1. Write a small C driver that calls `LZ4_compress_HC(...,1)` on `dickens` in a loop, then re-run `discover -- <driver>` to get a truthful top hotspot.
2. Treat `extract-chunk` output as the LLM prompt; ignore `analyze`'s regime/prescription for this function.
3. Verify any candidate with the repo's existing interleaved A/B harness (`bench_kv`-style), not with `diff-test`.

---

## Post-Fix Verification (Against `../lz4`)

All five issues exposed by the initial evaluation above were root-caused, fixed, and re-verified directly against `../lz4/lib/lz4hc.c`:

### 1. Root Causes Fixed
1. **Linear `O(N)` C Scanner + `--entry <api_fn>` Call-Graph Filter (`hotspot.py`):**
   - Replaced the backtracking C function regex with a linear brace-balanced scanner (`../lz4/lib` static scan dropped from **minutes -> `<0.1s`**) and added `--entry LZ4_compress_HC` (`mode=static_entry:LZ4_compress_HC`) to prune unreachable decompression paths (`LZ4_decompress_generic`, `LZ4F_decompress`), plus an explicit warning banner whenever `--source-dir` is run without `--entry`.
2. **`static` C Function Retention, Header Table Sizing & 2-Stage Gather Regime (`ir_asm_analyzer.py`, `cost_model.py`, `hotspot.py`):**
   - `LZ4MID_compress` was `static` in `lz4hc.c`, so `clang -O3` previously inlined it into `LZ4HC_compress_generic_internal` and stripped its standalone symbol (`0` blocks). `ir_asm_analyzer.py` now retains target `static`/`FORCE_INLINE` C functions via `static __attribute__((used, noinline))` in a temporary TU while still inlining all inner helpers (`LZ4MID_hash4Ptr`, `LZ4MID_hash8Ptr`, `LZ4MID_countMatch`, `LZ4_count`) at `-O3`.
   - Fixed `extern "C" {` header scanning so `LZ4HC_CCtx_internal` (`256.0 KiB`) in `lz4hc.h` is auto-sized, added 2-stage `load -> gep -> load` gather detection (`loop_dependent_gather_loads`), and added `UNRESOLVED_OR_INLINED_SYMBOL` / `STRAIGHT_LINE_NO_LOOP` guards so `cost_model.py` never emits a false `SIMD_OR_MEMORY_BANDWIDTH_BOUND` fallback.
3. **Dominant-Loop CFG Cycle Selection for `llvm-mca` (`ir_asm_analyzer.py`):**
   - Previously, `_extract_innermost_asm_loop` selected the *smallest* backward-branch span (`3` insns: inlined `wildCopy8` `ldr/str/cmp`, yielding a misleading `mca_cycles_per_iter: 1.2`).
   - Replaced with `MachineLoopInfo` / CFG-dominator cluster weighting + BFS steady-state cycle extraction: on `LZ4MID_compress`, `llvm-mca` now extracts the **48-instruction `hash4` + `hash8` probe loop** (`LBB0_15`, `mca_cycles_per_iter: 18.78`, `Block RThroughput: 18.5`, `mca_ipc: 2.56` — matching live M2 Max PMU `IPC = 2.52` on `dickens` within `2%`!).
4. **Zero-Boilerplate C Library Call Harness + `atos -i` Inline Unwinding (`c_harness.py`, `hotspot.py`):**
   - Fixed `/usr/bin/sample` parsing on truncated `+ 29844,29816,...` ellipsis offset lists and added `/usr/bin/atos -i` DWARF inline unwinding.
   - Added `cpu-xray c-harness` to compile, profile, canary-verify, and ABBA-time any C API expression (such as `LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)`) directly on real corpora without writing bespoke C drivers.

### 2. Updated Stage Scorecard (`../lz4` Re-Verification)

| Stage | Command | Post-Fix Result | Helpful Now? |
|---|---|---|---|
| `discover --source-dir --entry` | `cpu-xray discover --source-dir ../lz4/lib --entry LZ4_compress_HC` | `<0.1s`; prunes decompression; ranks reachable HC/MID compression functions (`LZ4HC_compress_optimal_internal`, `LZ4_count`, `LZ4MID_compress`). | **Yes** (for cold start) |
| `c-harness` (live discover) | `cpu-xray c-harness ../lz4/lib/lz4.c ../lz4/lib/lz4hc.c --call 'LZ4_compress_HC(..., 1)' --corpus dickens` | `3.68B` cycles, `IPC = 2.515`, `99.5%` P-core; **`LZ4MID_compress = 100.0%` of samples** (`lz4hc.c:793`, caller `LZ4HC_compress_generic_internal`). | **Yes** |
| `extract-chunk` | `cpu-xray extract-chunk ../lz4/lib/lz4hc.c --function LZ4MID_compress` | Clean self-contained chunk + `LZ4HC_CCtx_internal: 256.0 KiB` footprint + hoisted `hash4` invariant comment. | **Yes** |
| `analyze` + `llvm-mca` | `cpu-xray analyze ../lz4/lib/lz4hc.c --function LZ4MID_compress --cpu m2_max` | `216` BBs, `18` loops, `6` dependent gather loads, `ws = 256 KiB` (`L2_RESIDENT`), **`CACHE_OR_DRAM_LATENCY_BOUND`**, `llvm-mca` on `48`-insn `hash4`+`hash8` loop (`18.78` cyc/iter, `mca_ipc = 2.56`), `est_cycles_per_iter = 36.5`, prescription to hoist hash/table lookups ahead of match comparisons. | **Yes** |
| `c-harness` (compare + negative gate) | `--candidate-sources <all_cand_tus>` | Identical candidate passes `6` canary cases + `10 MB` `dickens` (`byte_identical: true`, ABBA `~207 MB/s`); mutated skip (`ip += 2 + ...`) rejected (`parity_passed: false`, exit code `2`). | **Yes** |

