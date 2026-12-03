# CPU X-RAY — Critique: Is It Helpful for lz4?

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

Took ~5 min (backgrounded). Output ranked by **static score** (loop intensity, table footprint), not measured time:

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

## What I would do next

1. Write a small C driver that calls `LZ4_compress_HC(...,1)` on `dickens` in a loop, then re-run `discover -- <driver>` to get a truthful top hotspot.
2. Treat `extract-chunk` output as the LLM prompt; ignore `analyze`'s regime/prescription for this function.
3. Verify any candidate with the repo's existing interleaved A/B harness (`bench_kv`-style), not with `diff-test`.
