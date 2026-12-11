# Case Study: Upstream `asg017/sqlite-vec` (`hunt` -> `iterate` -> `confirm` -> PRs)

- **Goal:** Use `cpu-xray` on a real third-party library rather than code it generated, and turn the result into upstream pull requests. Target: `vec0` KNN scans in [`asg017/sqlite-vec`](https://github.com/asg017/sqlite-vec) at `04d28bd` (`v0.1.10-alpha.4`).
- **Workload:** `bench_vec0.c` runs the full virtual-table path (`SELECT rowid, distance FROM vec_items WHERE embedding MATCH ? AND k = ? ORDER BY distance`) over 100k × 768-dim `int8` and 50k × 768-dim `float32` tables, so time includes blob reads, chunk iteration, distance kernels, and top-k selection.
- **Measurement:** `cpu-xray` PMU counters (`cycles`, `instructions`, `P-core` residency) plus A/A-controlled palindromic ABBA, 5 rounds, quiet-host waits, exact stdout parity on every trial.
- **Outcome:** 3 focused upstream PRs — [#377](https://github.com/asg017/sqlite-vec/pull/377) (ARMv8.2 NEON `int8`), [#378](https://github.com/asg017/sqlite-vec/pull/378) (`min_idx`), [#379](https://github.com/asg017/sqlite-vec/pull/379) (x86-64 AVX/AVX2) — after an adversarial review caught two release-blocking bugs.

---

## 1. Discovery: What the Profile Said

`cpu-xray hunt --instructions` / `discover --instructions` on the unmodified upstream tree ranked:

| Symptom | Evidence | Root cause |
|---|---|---|
| `int8` cosine dominated by scalar work | `cosine_int8` with no dot-product path | ARMv8.2 `SDOT` never used; the scalar loop re-widened `i8 → i16 → i32` |
| `int8` L2 similar | `l2_sqr_int8_neon` at 8 bytes/iter | No `SABD`/`UDOT`; also `i32` accumulation that overflows on large `d` |
| `min_idx` at 18–23% of the query | `min_idx` in `vec0Filter_knn_chunks_iter` | $O(n \cdot k)$ repeated linear scan (`k` full passes over each chunk) |
| cosine rescans recompute `bMag` | 3 dot products per candidate | `sqrtf(bMag)` and the full `bMag` reduction repeated for every row |
| x86-64 `int8` fully scalar | no `l2_sqr_int8_avx` / `cosine_int8_avx` | SIMD existed only for `float32`, and only when `d % 16 == 0` |

## 2. Iteration Ledger (Apple M2 Max, `arm64`)

Each row was accepted only after exact parity plus an A/A-controlled ABBA win (`cpu-xray iterate --rounds 5 --promote`).

| Iter | Hypothesis / Change | Verdict | Wall | Cycles | Ins |
|---:|---|---|---:|---:|---:|
| 1 | ARMv8.2 `SDOT` (`vdotq_s32`) 64 B/iter in `cosine_int8_neon` | `ACCEPTED` (after two noisy/control-failed retries) | `2.269x` | `2.288x` | `0.537x` |
| 2 | `SABD`+`UDOT` (`vabdq_s8` → `vdotq_u32`) 64 B/iter in `l2_sqr_int8_neon` | `ACCEPTED` | `1.574x` | `1.582x` | `0.407x` |
| 3 | Hoist `queryNorm` out of the chunk loop (drops 1/3 `SDOT`s + `sqrtf(bMag)`) | `ACCEPTED` (after a bit-exactness fix) | `1.039x` | `1.037x` | `0.896x` |
| 4 | Exact-tie $O(n \log k)$ max-heap `min_idx` + cached `worst_dist` | `ACCEPTED` | `1.116x` | `1.115x` | `0.796x` |

`cpu-xray confirm` on the cumulative candidate (before splitting):

| Gate | Result |
|---|---|
| Cumulative vs frozen baseline, `int8` cosine 100k × 768d, `k=20`, 30q | `354.65 ms → 138.19 ms`, **`2.57x`** wall (95% CI `[2.55x, 2.60x]`), **`2.59x`** cycles, **`0.383x`** instructions, energy `1845.52 → 798.97 mJ`, CV `2.19%`, P-core `99.89%` |
| Held-out 1 — `int8` cosine, `k=100` | `2.704x` wall, parity PASS |
| Held-out 2 — `int8` L2 | `1.742x` wall, parity PASS |
| Held-out 3 — `float32` cosine | `1.045x` wall, parity PASS |
| Held-out 4 — `float32` L2 | `1.033x` wall, parity PASS |
| Unit tests + adversarial edge suite | `2/2` PASS → `SHIP_READY` |

## 3. Adversarial Review: Two Release-Blocking Bugs

Reviewing the diff line-by-line (not just trusting the ABBA verdict) found defects that no benchmark would have surfaced:

### P0 — `NaN` poisoned `min_idx` (reproduced live)
A zero-vector cosine distance is `NaN`. With the naive max-heap, `d_i < NaN` is always false, so once `NaN` reached `out[0]` every remaining finite candidate was dropped:

```text
-- row 1 = [0,0,0,0] (NaN), row 6 = [1,0,0,0] (distance 0.0), k = 2
[(2, 2.0), (1, None)]      -- exact match row 6 silently lost
```

Fix: a total strict order (`NaN` strictly worse than any finite distance, larger index wins among `NaN`s), with a hot path of `if (!(d_i > worst_dist) && min_idx_is_worse(...))` that adds no `isnan` cost to normal rejections.

### P0 — Out-of-bounds pointer subtraction (UB)
16 SIMD loops used `while (p <= pEnd - 64)`. When `d < 64` the expression forms a pointer before the allocation — undefined behavior under C99/C11 §6.5.6, flagged by UBSan, and wrappable on 32-bit. Fix: `while ((size_t)(pEnd - p) >= 64)`.

### P1 — 32-bit horizontal reductions overflowed (reproduced live)
`vaddvq_s32` / `vaddvq_u32` sum four lanes in 32 bits *before* widening. With `a = [-128]*d`, `b = [127]*d`:

| Build | `d` | L2 got | L2 expected | Cosine got |
|---|---:|---:|---:|---:|
| ARMv8.0 non-DOTPROD | 70,000 | `4294967296.0` | `67466.66` | `2.0` |
| ARMv8.0 non-DOTPROD | 270,000 | `19413.42` | `132501.89` | `NULL` (`NaN`) |
| ARMv8.2 DOTPROD | 270,000 | `19413.42` | `132501.89` | `2.0` |
| ARMv8.2 DOTPROD | 530,000 | `10174.07` | `185642.80` | `NULL` (`NaN`) |

This also exposed a **pre-existing upstream bug**: unmodified `l2_sqr_int8_neon` returned `16024.44` instead of `67466.66` at `d = 70,000`. Fix: strip 32-bit accumulators every 4096 elements and drain via widening `vaddlvq_*` (NEON) / `int64` sums (AVX2), plus unsigned `vabdq_s8` → `vmlal_u16` in the ARMv8.0 path.

### P1/P2 — Mergeability
- One `+916/-181` PR mixed four orthogonal changes → split into three reviewable PRs.
- ~240 LOC of duplicated `*_with_bmag` loops removed (kept the hoisting, not the copy).
- `static inline` (unused anywhere else in 11k lines) → plain `static`; unused `PORTABLE_ALIGN64` dropped.
- `Makefile` host `uname -m` → `$(CC) -dumpmachine` so cross-compiles are not mis-detected.
- `d ∈ [8,15]` `int8` L2 demoted to scalar by the new 16-byte-only loop → added an 8-byte NEON tail.

## 4. Split PRs and Standalone Numbers

### #377 — ARMv8.2 `SDOT`/`UDOT` + 64-bit NEON `int8` (`+227/-120`)

Apple M2 Max, A/A-controlled 5-round ABBA, exact stdout parity:

| Workload | Baseline | Candidate | Wall | Cycles | Ins |
|---|---:|---:|---:|---:|---:|
| `int8` cosine, `k=20`, 30q | 354.00 ms | 154.62 ms | **`2.29x`** (CI `[2.27x, 2.31x]`) | `2.30x` | `0.569x` |
| `int8` cosine, `k=100`, 30q | 526.17 ms | 329.10 ms | **`1.60x`** | `1.60x` | `0.709x` |
| `int8` L2, `k=20`, 40q | 304.12 ms | 190.67 ms | **`1.60x`** | `1.60x` | `0.435x` |

### #378 — Exact-tie, `NaN`-safe $O(n \log k)$ `min_idx` (`+210/-69`)

Host was on battery (wall clock DVFS-throttled), so PMU cycles are the stable metric; byte-identical stdout vs `main` across 4 workloads × `k ∈ {1,5,20,100}`:

| Workload | Cycles (95% CI) | Wall | Ins |
|---|---:|---:|---:|
| `int8` cosine, `k=100` | **`1.353x`** (`[1.344, 1.361]`) | `1.330x` | `0.662x` |
| `float32` L2, `k=100` | **`1.262x`** (`[1.243, 1.273]`) | `1.258x` | `0.725x` |
| `int8` cosine, `k=20` | **`1.047x`** (`[1.045, 1.056]`) | `1.045x` | `0.908x` |

### #379 — AVX2 `int8` + 4-accumulator tail-safe AVX `float32` (`+282/-24`)

Intel Xeon Platinum 8481C (`c3-standard-4`, Ubuntu 24.04, `gcc -O3`, `taskset -c 0`, 3-round ABBA, exact rowid + `<=1 ULP` parity):

| Workload | Baseline | AVX2 | AVX2+FMA |
|---|---:|---:|---:|
| `int8` cosine, `k=20`, 30q | 3836.9 ms | 503.8 ms (**`7.62x`**) | 500.0 ms (**`7.67x`**) |
| `int8` L2, `k=20`, 40q | 2525.0 ms | 539.7 ms (**`4.68x`**) | 540.9 ms (**`4.67x`**) |
| `float32` cosine, `k=20`, 40q | 2202.7 ms | 977.7 ms (**`2.25x`**) | 955.8 ms (**`2.30x`**) |
| `float32` L2, `k=20`, 40q | 944.8 ms | 938.6 ms (`1.01x`) | 921.6 ms (`1.03x`) |

On the original combined branch the x86-64 stack reached **`10.25x`** on `int8` cosine (`3819.0 → 372.5 ms`) once `min_idx` was also included.

## 5. Verification Matrix

| Check | #377 | #378 | #379 |
|---|---|---|---|
| `make loadable static amalgamation`, `-Wall -Wextra` | clean | clean | clean |
| Upstream pytest (241 tests, 204 snapshots) | 241 passed | 241 passed | 240 passed (`x86_64`-scoped overflow test skips on ARM) |
| ARMv8.0 non-DOTPROD (`-march=armv8-a`) | 46 passed | — | — |
| Pure scalar (`OMIT_SIMD=1`, Windows/WASM parity) | 46 passed | — | — |
| ASan + UBSan (`-fsanitize=address,undefined,pointer-overflow`) | pass | pass | pass (x86-64) |
| 18 odd dims + `INT8_MIN/MAX` differential | pass | — | pass |
| `70k/270k/530k` int8 overflow | pass | — | pass (x86-64) |
| Exact stdout parity vs `main`, 4 DBs × `k ∈ {1,5,20,100}` | pass | pass | pass |
| New regression tests | odd dims, overflow | ties, `NaN`, sparse deletes | odd dims, overflow |

Temporary x86-64 verification VMs were created with a server-side failsafe (`--max-run-duration=15m --instance-termination-action=DELETE --maintenance-policy=TERMINATE`) so a dropped connection cannot leave a billable instance running.

## 6. Reproduce

```bash
cd docs/case-studies/sqlite-vec-upstream

make setup            # clone asg017/sqlite-vec at 04d28bd, vendor SQLite, build dist/vec0
make db               # 4 DBs: 50k x 768 f32, 100k x 768 int8
make test             # 18 dims x INT8_MIN/MAX x ties/deletes x k={1,5,20,100}

# Candidate checkout (any of the three PRs), then build a second binary:
(cd sqlite-vec && git fetch origin pull/377/head && git checkout FETCH_HEAD)
make bench OUT=bench_pr377

# Exact parity + A/A-controlled ABBA against the frozen baseline:
cpu-xray abba --fixed-work --rounds 5 --control --wait-quiet-seconds 60 \
  --base "./bench_vec0 query db/i8_cos.db int8_cosine 768 20 30" \
  --cand "./bench_pr377 query db/i8_cos.db int8_cosine 768 20 30"
```

`test_svec_edges.py` also accepts `CPU_XRAY_BASELINE_BIN` / `CPU_XRAY_CANDIDATE_BIN` (as passed by `cpu-xray confirm --test-cmd`) to diff both binaries across the four databases and `k ∈ {1,5,20,100}`.

## 7. Notes

- Benchmarks are warm-cache; cold-disk regimes are not established.
- The `k=20` wall numbers were taken on a quiet, plugged-in host; the `#378` run happened on battery, which is why its table leads with PMU cycles. `cpu-xray` treats cycle/instruction evidence and A/A controls as the acceptance signal, not single-shot wall time.
- `#379` overlaps [#364](https://github.com/asg017/sqlite-vec/pull/364) on `float32` AVX cosine; all three PRs were disclosed as `cpu-xray`-profiled and AI-assisted.
