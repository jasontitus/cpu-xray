# Sealed Compilation Provenance & Call-Sequence Replay

**Status:** Implemented, subjected to two independent adversarial review passes (pre-hardening + post-hardening/architectural design), hardened, and verified (`97` test cases across `test_compilation`, `test_sequence`, `test_harness_review`, `test_cli_review`, `test_autotune_review`, `test_cpu_xray`, plus live PMU dilution and 2000-step scaling measurements).

---

## 1. Transfer Map from `metal-xray`

| `metal-xray` component | Status in `cpu-xray` | Disposition |
|---|---|---|
| `capture_provenance.py` | **Ported** → `src/cpu_xray/compilation.py` | Sealed C/C++ recipe (`objects` and `executable` modes), depfile-driven header freezing, deterministic double-rebuild, strict finite compile/link flag allowlists, sanitized build environment, GNU Make depfile closure, `nm` defined-symbol + C++ demangling checks, `sealed_rel=path` candidate mapping for sources **and sealed headers** (`kind: header`), `prepare-candidate` / `verify-candidate`. |
| `capture.py` bundle contract & per-step checkpoint oracle | **Ported** → `src/cpu_xray/sequence.py` | Sealed call-sequence bundles (`sequence.json`, `trace.jsonl`, content-addressed `inputs/<sha>.bin`) with per-step FNV-1a-64 + FIPS 180-4 SHA-256 digests, `size_mode: ret\|capacity\|expr` (`size_expr`), guard canaries, and post-pass input-mutation checks. |
| `capture_requests.py` (source-level boundary instrumentation) | **Adapted** → `-DCPU_XRAY_RECORD` driver hook in `sequence.py` | Source-level recording inside the generated table-driven C/C++ harness driver (no runtime interception or OS record/replay); seeds pure-API recordings with verify-only `diff_tester._edge_corpora()` + timed corpus. |
| `capture_benchmark.py` (reset policy, byte-level oracle coverage, A/A controls) | **Ported** → `sequence.py` (`before_sample` / `before_step` / `never`, `scope.coverage`, split input/output `oracle_coverage`, `control_only`) | 2-pass verify exercises handle `reset` directly (at both record and replay time); `control_only` enforces hardware PMU/residency/quiet/CV `<= 5%` and `[0.98, 1.02]` across before, main, and after phases. |
| `search.py` | Already present → `src/cpu_xray/hypotheses.py` | No duplicate port needed. |
| `native_cpu_profile.py` | Already back-ported from `cpu-xray`'s `trace_instructions.py` | No port needed. |
| `experiments.py` / `measurement.py` controls | Already present → `experiments.py` + `abba --control` (`[0.98, 1.02]`) | Shared control band already in place. |
| `fusion_planner.py`, `engine_*`, `chip_profiles.py`, `air_analyzer.py`, `msl_source.py`, `function_proposals.py` | **Skipped** | GPU/Metal/served-engine specific. |

---

## 2. Why Call-Boundary Replay Works on CPU

CPU replay cannot replay the *original binary's instruction stream* against a candidate because the candidate executes different instructions by definition, and macOS has no `rr` / ptrace single-step deterministic process replay. Separating **data + call schedule** from **code** works at the C/C++ API boundary:

- **Pure steps** (`fn(IN, IN_LEN, OUT, OUT_CAP)`): directly match `c-harness`'s contract.
- **Stateful steps** (`fn(handle, ...)`): declare handle `declaration`, `init`, `reset`, and `destroy` expressions; replay always reconstructs state by re-executing `init`/`reset` from a clean start rather than snapshotting pointer-bearing heap structures.
- **Timing variability is a measurement gate, not a replay blocker**: both `metal-xray` and `cpu-xray` use the identical `[0.98, 1.02]` A/A control band. Correctness verification (per-step SHA-256 + FNV-1a-64 + canaries + 2-pass reset checks) is strictly separated from timed `iters` ABBA runs.

---

## 3. Verification & Empirical Before/After Measurements

### Automated test suites
- `test_compilation` + `test_sequence` (**19/19 OK**, `65.8s`): covers `objects`/`executable` sealing, deterministic rebuild with `-g`, tamper detection, unsealed include rejection, flag allowlists (`-Delse=if(0)`, `-D__volatile__=`, `-finstrument-functions`, `-flto`, `-Wc++-compat`, `-mbranch-protection=standard`), C++ demangled entrypoints, depfile-driven header freezing with unrelated symlinks, `sealed_rel=path` mapping, strict library `-Wdeclaration-after-statement -Werror`, `size_mode="expr"` + NO-OP catching, 2-pass record reset checks, live sealed `environment` propagation into `iters`, `control_only` PMU/CV gates, private-FD + nonce + sentinel anti-spoof, 8-in/8-out x86-64 barriers, and 1000-step deduplicated table-driven replay.
- `test_cli_review` + `test_autotune_review` + `test_cpu_xray` + `test_harness_review`: all caller tests verified alongside the new suites (note: pre-existing `test_harness_review.test_candidate_timeout_does_not_prevent_next_candidate` uses a `0.2s` baseline run timeout that can trip macOS Gatekeeper/AMFI first-exec latency under high host load).

### Live probe improvements from Pass-2 design fixes

| Measurement | Before Pass-2 Fix | After Pass-2 Fix |
|---|---|---|
| 16 MiB fast transform (`sequence.py` ABBA `wall_speedup` / `cyc_ratio`) | `1.317x` / `1.317x` (**4.2×–4.85× attenuation** from startup scalar SHA-256 + `reps=4`) | **`5.017x` / `5.409x`** (`ins_ratio=0.0481`, `cand_ipc=1.75` — zero SHA-256 dilution via private `0700` pre-verified staging dir + ~200 ms rep calibration) |
| 2000-step sequence driver: generated C size | `8.76 MiB` (`128.2k` LOC) | **`759.3 KiB`** (table-driven `switch` dispatch + deduplicated inputs) |
| 2000-step sequence driver: `clang -O3 -c` compile time | `19.07 s` | **`0.198 s`** (**96× faster**) |
| 2000-step sequence driver: `__text` machine code size | `2.05 MiB` (`88.2 KiB` in `cpu_xray_run_timed`, 2.75× x86 L1I) | **`7.75 KiB`** total `__text` (**270× smaller**, zero L1I overflow) |
| 8-in + 8-out step `clang -arch x86_64 -O3 -c` | Failed (`inline assembly requires more registers than available`) | **OK** (one-operand-per-buffer memory barriers) |
| Live 4-step stateful streaming A/A on host (`reps=512`, `rounds=5`) | — | `wall=0.9966`, `cycles=1.00004`, `cv=4.61%` (host-load gate cleanly flagged `HIGH_HOST_LOAD(loadavg_1m=8.261)`) |

---

## 4. Adversarial Review Disposition (Pass 1 + Pass 2)

Four independent read-only audits ran across two passes (`AdversarialCodeReview`, `AdversarialSecurityReview`, `PostHardeningAudit`, and `AdversarialDesignReview`). Every confirmed bug and bypass was fixed and locked down with regression tests:

| Pass / ID | Severity | Finding | Fix landed |
|---|---|---|---|
| P1 `C1` / `Sec #5` | Critical | `--provenance` in `c-harness`/`sequence` skipped `require_complete=True`, compiled live headers, ignored `link_inputs`, skipped depfile closure | `_compile_driver` stages a fresh frozen workspace from `sealed_manifest["files"]`, enforces `require_complete=True` on baseline, links sealed `link_inputs`, and checks depfiles on both library TUs and the generated driver TU. |
| P2 `A1` | Critical | Startup scalar C SHA-256 inside `iters` diluted 16 MiB ABBA ratios by 4.2×–4.85× and corrupted `cand_ipc` | Unique inputs are copied & verified once into a private `0700` staging dir (re-hashed after ABBA); `iters` skips per-trial SHA-256 and calibrates `reps` to ~200 ms of actual kernel work. |
| P2 `A2` / `Sec2 #4` | Critical | Sealed `manifest["environment"]` dropped in `iters` and `c-harness` probes/ABBA (inheriting ambient `os.environ`) | Plumbed `env` through `profiler.exec_with_counters`, `run_abba_comparison`, `diff_tester._probe`/`_exact_capacity_checks`, and `hotspot.discover_hotspots_live`; forwarded `_sanitized_env(manifest["environment"])`. |
| P2 `A3` | Critical | Return-0-means-OK APIs (`zlib`/`zstd`) silently hashed 0 bytes of `OUT` under `size_mode="ret"` while lumping input+output into one `bytes_checked` metric | Added `size_mode="expr"` + `size_expr`, split `oracle_coverage` into `input_bytes_checked_per_pass` and `output_bytes_checked_per_pass`, and failed closed on 0-byte recorded outputs for non-empty inputs under `size_mode="ret"` unless `allow_empty_output: true`. |
| P1 `Sec #2` / P2 `Sec2 #1–2, #10` | Critical | Flag denylist bypasses; `-Delse=if(0)` / `-D__volatile__=` hijacking driver; permissive `-f` wildcard (`-finstrument-functions`, `-foptimization-record-file`, `-flto`, `-shared`); false rejects on `-Wc++-compat` and parameterized `-m` flags | Replaced with strict finite `-f` allowlist, strict C/C++ keyword/stdlib/`__*`/literal-only `-D` validator, `+` in `-W` regex, safe parameterized `-m` allowlist, removed `-shared`/`-s` from link allowlist, and decoupled driver compile flags from library flags. |
| P1 `Sec #3–4` / P2 `Sec2 #11` | Critical / Med | Ambient/manifest env hijack; `verify_candidate` missing recipe/unchanged-file/object cross-checks; `verify_compilation` missing `build_argv`/entrypoint/extra-workspace-file checks; uncaught `TypeError`/`KeyError` | Added `_sanitized_env()`, full recipe/file/object/extra-file/entrypoint cross-checks, and explicit type validation before indexing. |
| P1 `H1` / `Sec #1` / P2 `Sec2 #7` | High / Med | Shared `stdout` evidence channel allowed noisy library output or `SEQ:` spoof + early `exit(0)`; `atoi(ev_fd)` / `stdout` fallback; `RECORD:` after sentinel; $O(N^2)$ input scans | Private inherited `TemporaryFile` FD (`ev_fd >= 3`, `strtol`, no `stdout` fallback) + per-run 128-bit nonce + completion sentinel + strict JSON parsing + $O(N)$ indexed input checks + `stdout=DEVNULL`. |
| P2 `A4–A7` / `Sec2 #3, #5, #12` | High | Strict library `-Werror`/`-W*`/`-std=c89`/`-std=c11` (Linux glibc) broke driver; C++ mangled symbols failed `nm`; `os.walk` over `include_dirs` copied repos & tripped on unrelated symlinks; basename-only matching broke docs & out-of-tree candidates | Driver compiled with driver-owned flags + `_POSIX_C_SOURCE 200809L`; `c++filt`/`llvm-cxxfilt` C++ demangling in `_entrypoint_defined`; `-M` depfile-driven header freezing; `sealed_rel=candidate_path` mapping; `mode="objects"` enforced for driver-linked `--provenance`; doc examples fixed. |
| P1 `Sec #6–15, #18` / P2 `Sec2 #8–9, #13–14` | High / Med | Injection/digraphs/absolute `includes`; intermediate symlinks & FIFO hangs; Make depfile `:` / `\\` edge cases; unvalidated `trace.jsonl`; hardcoded 45s timeout; `trace.jsonl` self-check | `openat(O_DIRECTORY\|O_NOFOLLOW)` + `O_NONBLOCK` C loader; fixed `-MT cpu_xray_target.o` + GNU Make lexer; `trace.jsonl` consistency verified at both seal and validate; caller timeout forwarded; cleanup-on-failure everywhere. |
| P2 `A8–A10` / `Sec2 #6` / `B4` | Medium | Redundant step-0 reset under `before_step`; `control_only` passed without PMU or on noisy CV; 7 edge cases timed inside `iters`; unrolled 2000-step codegen blew up compile time & L1I; broken reset uncaught during `record` | Guarded step-0 reset on `pass > 0` / `r > 0`; full hardware PMU/residency/quiet/CV `<= 5%` gate on `control_only`; `timed: false` for verify-only edge regimes; table-driven driver + content-addressed input dedup; 2-pass reset check during `record_sequence`. |

---

## 5. Choosing the Right Mode: Library API vs. CLI Binary

| What you are optimizing | Right `cpu-xray` workflow | Why |
|---|---|---|
| **C/C++ library function or stateful stream API** (e.g., `LZ4_compress_HC`, `ZSTD_compressCCtx`, `ZSTD_compressStream2`, `simdjson` parser wrapper) | `seal-compilation` → `c-harness --record` / `--sequence` → `c-harness --sequence ... --provenance ... --candidate-sources ... --control` | Captures exact per-step output SHA-256 + FNV-1a-64 oracles, enforces identical sealed compiler/flags/headers, and isolates the kernel from CLI file I/O. |
| **Standalone CLI command binary** (e.g., `zstd` CLI, `simdjson` bench binary, `lz4r-bench`, `rg`, `jq`, Rust/Zig/C/C++ executables) | `discover --instructions` → freeze baseline binary → `dossier --sampled-profile` → `experiment manifest.json` → `abba --fixed-work --control` → `compare-release` | Benchmarks the real end-to-end release binary with full LTO/link order, verifies stdout/exit parity via `verify_args`, and enforces A/A controls + confirmation rounds. |
| **Comparing two arbitrary commands quickly** | `abba --fixed-work --rounds 5 --wait-quiet-seconds 60 --control --base "..." --cand "..."` | Fast palindromic hardware-counter comparison with before/after A/A gates. |

---

## 6. End-to-End Cookbooks: `zstd`, `simdjson`, and CLI Binaries

### Cookbook A: `zstd`

#### A1. `zstd` as a C library (sealed compilation + stateful `ZSTD_CCtx` sequence replay)

`ZSTD_compressCCtx` fits directly into `sequence.py` with a reusable `ZSTD_CCtx *` handle (reused across chunks just like a real server, with `ZSTD_CCtx_reset` between passes):

1. **Seal the `zstd` library compilation (`zstd_recipe.json`):**
   ```json
   {
     "version": 1,
     "mode": "objects",
     "compiler": "clang",
     "source_root": "/path/to/zstd/lib",
     "sources": [
       "common/debug.c", "common/entropy_common.c", "common/error_private.c",
       "common/fse_decompress.c", "common/pool.c", "common/threading.c",
       "common/xxhash.c", "common/zstd_common.c",
       "compress/fse_compress.c", "compress/hist.c", "compress/huf_compress.c",
       "compress/zstd_compress.c", "compress/zstd_compress_literals.c",
       "compress/zstd_compress_sequences.c", "compress/zstd_compress_superblock.c",
       "compress/zstd_double_fast.c", "compress/zstd_fast.c", "compress/zstd_lazy.c",
       "compress/zstd_ldm.c", "compress/zstd_opt.c", "compress/zstdmt_compress.c"
     ],
     "include_dirs": [".", "common", "compress"],
     "headers": ["zstd.h"],
     "compile_flags": ["-O3", "-g", "-std=c11", "-DZSTD_DISABLE_ASM=1"],
     "entrypoint": "ZSTD_compressCCtx"
   }
   ```
   ```bash
   cpu-xray seal-compilation zstd_recipe.json --output results/zstd_sealed
   cpu-xray verify-compilation results/zstd_sealed/provenance.json
   ```

2. **Record a pure single-call sequence (`ZSTD_compress`) OR a stateful multi-chunk `ZSTD_CCtx` sequence (`zstd_seq_spec.json`):**
   ```bash
   # Option 1 (zero-spec): 7 edge regimes (verify-only) + real Silesia corpus (timed)
   cpu-xray c-harness /path/to/zstd/lib/common/*.c /path/to/zstd/lib/compress/*.c \
     --call 'ZSTD_compress(OUT, OUT_CAP, IN, IN_LEN, 3)' \
     --headers zstd.h \
     --corpus /path/to/silesia/dickens \
     --provenance results/zstd_sealed/provenance.json \
     --record results/zstd_pure_seq
   ```
   For **stateful `ZSTD_CCtx` reuse** across heterogeneous chunks (`zstd_seq_spec.json`):
   ```json
   {
     "version": 1,
     "kind": "cpu_call_sequence",
     "complete": false,
     "scope": {
       "boundary": "c_api",
       "scheduling": "single_threaded_serialized",
       "oracle": "per-step",
       "reset": "before_sample",
       "idempotent": false,
       "coverage": {"handles": true, "globals": [], "threads": false, "syscalls": false, "io": false}
     },
     "entrypoint": "ZSTD_compressCCtx",
     "includes": ["zstd.h"],
     "handles": [{
       "id": "cctx",
       "declaration": "ZSTD_CCtx *cctx = NULL;",
       "init": "cctx = ZSTD_createCCtx()",
       "reset": "ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only)",
       "destroy": "ZSTD_freeCCtx(cctx)"
     }],
     "steps": [
       {
         "index": 0,
         "label": "silesia_xml_chunk",
         "call": "ZSTD_compressCCtx(cctx, OUT, OUT_CAP, IN, IN_LEN, 3)",
         "inputs": [{"name": "IN", "path": "chunks/xml_256k.bin", "sha256": "<sha256>", "size": 262144}],
         "outputs": [{"name": "OUT", "capacity": 300000}],
         "work": {"bytes_per_operation": 262144, "operations": 1}
       },
       {
         "index": 1,
         "label": "silesia_dickens_chunk",
         "call": "ZSTD_compressCCtx(cctx, OUT, OUT_CAP, IN, IN_LEN, 3)",
         "inputs": [{"name": "IN", "path": "chunks/dickens_512k.bin", "sha256": "<sha256>", "size": 524288}],
         "outputs": [{"name": "OUT", "capacity": 600000}],
         "work": {"bytes_per_operation": 524288, "operations": 1}
       }
     ],
     "limitations": ["Single-threaded ZSTD_CCtx reuse; does not cover ZSTDMT worker threads."]
   }
   ```
   *(Tip for struct-based streaming `ZSTD_compressStream2`: declare a tiny 10-line helper in a sealed adapter TU, e.g. `long long zstd_stream_chunk(ZSTD_CCtx *cctx, const uint8_t *in, size_t n, uint8_t *out, size_t cap)`, or store `ZSTD_outBuffer out_buf;` as a handle and set `"size_mode": "expr", "size_expr": "out_buf.pos"` so output bytes are hashed even when `ZSTD_compressStream2` returns `0`!)*

3. **Record, validate baseline A/A stability, and replay a candidate TU (`compress/zstd_double_fast.c`):**
   ```bash
   # Record and seal oracles (runs 2 passes to prove ZSTD_CCtx_reset reproduces pass 0)
   cpu-xray c-harness /path/to/zstd/lib/common/*.c /path/to/zstd/lib/compress/*.c \
     --sequence zstd_seq_spec.json \
     --provenance results/zstd_sealed/provenance.json \
     --record results/zstd_cctx_seq

   # Validate bundle + check baseline A/A stability inside [0.98, 1.02]
   cpu-xray sequence-validate results/zstd_cctx_seq/trace.jsonl
   cpu-xray c-harness /path/to/zstd/lib/common/*.c /path/to/zstd/lib/compress/*.c \
     --sequence results/zstd_cctx_seq --control --rounds 5 --wait-quiet-seconds 30

   # Replay a candidate edit (explicit `sealed_rel=path` replaces ONLY that TU inside the sealed tree!)
   cpu-xray c-harness /path/to/zstd/lib/common/*.c /path/to/zstd/lib/compress/*.c \
     --sequence results/zstd_cctx_seq \
     --candidate-sources compress/zstd_double_fast.c=/tmp/cand_zstd_double_fast.c \
     --rounds 5 --control --wait-quiet-seconds 30
   ```

#### A2. `zstd` as a standalone CLI binary (full release binary + LTO)

When benchmarking the real `zstd` CLI executable (including frame headers, async I/O, and release link order — see also [`docs/case-studies/zstd-1.6.0/`](case-studies/zstd-1.6.0/README.md)):

```bash
# 1. Build unmodified baseline with optimized DWARF (`-O3 -g`) and freeze it outside the build tree
make -C /path/to/zstd MOREFLAGS="-O3 -g" zstd
cp /path/to/zstd/programs/zstd /tmp/zstd_frozen_base

# 2. Profile exact release instructions & hotspots on a real corpus
cpu-xray discover --instructions --seconds 2 --warmup-seconds 0.3 --json \
  -- /tmp/zstd_frozen_base -3 -f /path/to/silesia/dickens -o /dev/null > results/zstd_base_profile.json
cpu-xray analyze /path/to/zstd/lib/compress/zstd_double_fast.c \
  --function ZSTD_compressBlock_doubleFast_noDict_generic \
  --sampled-profile results/zstd_base_profile.json --cpu local

# 3. Edit candidate, rebuild `/path/to/zstd/programs/zstd`, verify bit-identical output + round-trip
/tmp/zstd_frozen_base -3 -c /path/to/silesia/dickens > /tmp/base.zst
/path/to/zstd/programs/zstd -3 -c /path/to/silesia/dickens > /tmp/cand.zst
cmp /tmp/base.zst /tmp/cand.zst && /path/to/zstd/programs/zstd -t /tmp/cand.zst

# 4. Run A/A-controlled fixed-work ABBA (pin a CPU set on Linux if zstd uses async writer threads)
cpu-xray abba --fixed-work --rounds 5 --wait-quiet-seconds 60 --control \
  --base "/tmp/zstd_frozen_base -3 -f /path/to/silesia/dickens -o /dev/null" \
  --cand "/path/to/zstd/programs/zstd -3 -f /path/to/silesia/dickens -o /dev/null"
```

---

### Cookbook B: `simdjson` (C++ single-header / amalgamated library & CLI bench)

`simdjson` ships an amalgamated `singleheader/simdjson.cpp` + `simdjson.h` (C++17). Because `simdjson::ondemand::parser` uses C++ classes and `padded_string_view`, add a 15-line C++ adapter TU (`simdjson_adapter.cpp`) sealed alongside `simdjson.cpp` — `compilation.py` supports `clang++` and demangles C++ entrypoints automatically!

1. **Create a thin sealed adapter (`simdjson_adapter.h` + `simdjson_adapter.cpp`):**
   ```cpp
   // simdjson_adapter.h
   #pragma once
   #include <cstddef>
   #include <cstdint>
   #include "simdjson.h"

   struct simdjson_ctx {
       simdjson::ondemand::parser parser;
       uint8_t *padded = nullptr;
       size_t padded_cap = 0;
   };
   simdjson_ctx *sj_init(void);
   void sj_free(simdjson_ctx *ctx);
   // Parses JSON and writes a deterministic 8-byte summary (document element count / checksum) to out[0..7].
   long long sj_parse_count(simdjson_ctx *ctx, const uint8_t *inp, size_t n, uint8_t *out, size_t cap);
   ```
   *(In `sj_parse_count`, copy `inp[0..n]` into `ctx->padded` with `SIMDJSON_PADDING` trailing zero bytes, call `ctx->parser.iterate(simdjson::padded_string_view(...))`, count fields/values or serialize a deterministic digest into `out[0..7]`, and return `8` — or return `0` on parse error and use `size_mode: "capacity"` with `capacity: 8`!)*

2. **Seal the C++ compilation (`simdjson_recipe.json`):**
   ```json
   {
     "version": 1,
     "mode": "objects",
     "compiler": "clang++",
     "source_root": "/path/to/simdjson_work",
     "sources": ["simdjson.cpp", "simdjson_adapter.cpp"],
     "include_dirs": ["."],
     "headers": ["simdjson.h", "simdjson_adapter.h"],
     "compile_flags": ["-O3", "-g", "-std=c++17", "-fno-exceptions"],
     "entrypoint": "sj_parse_count"
   }
   ```
   ```bash
   cpu-xray seal-compilation simdjson_recipe.json --output results/sj_sealed
   cpu-xray verify-compilation results/sj_sealed/provenance.json
   ```

3. **Record a multi-document JSON corpus sequence (`sj_spec.json` with `twitter.json`, `canada.json`, `citm_catalog.json`) and replay candidate `simdjson.cpp`:**
   ```bash
   # Record sealed sequence bound to compilation provenance (also inspect JSON lexical stats!)
   cpu-xray workload /path/to/twitter.json
   cpu-xray c-harness /path/to/simdjson_work/simdjson.cpp /path/to/simdjson_work/simdjson_adapter.cpp \
     --sequence sj_spec.json \
     --provenance results/sj_sealed/provenance.json \
     --record results/sj_seq

   # Verify baseline + control-only A/A
   cpu-xray c-harness /path/to/simdjson_work/simdjson.cpp /path/to/simdjson_work/simdjson_adapter.cpp \
     --sequence results/sj_seq --control --rounds 5

   # Compare a candidate optimization in simdjson.cpp (adapter & headers stay frozen from the seal!)
   cpu-xray c-harness /path/to/simdjson_work/simdjson.cpp /path/to/simdjson_work/simdjson_adapter.cpp \
     --sequence results/sj_seq \
     --candidate-sources simdjson.cpp=/tmp/cand_simdjson.cpp \
     --rounds 5 --control --wait-quiet-seconds 30
   ```

4. **If optimizing `simdjson`'s own CLI benchmark (`parse` / `bench_ondemand`):** Use Cookbook C below + `cpu-xray review-simd --sampled-profile ... --workload twitter.json --workload-domain json-strings`!

---

### Cookbook C: Any Standalone CLI Command Binary (Rust, Zig, C, C++)

For any CLI tool or benchmark binary (`zstd`, `rg`, `jq`, `lz4r-bench`, `simdjson` `parse`, custom Rust/Zig binaries), use **`experiment` + `discover --instructions` + `abba --control`** (not `c-harness`, which links C/C++ library TUs into a generated driver):

1. **Freeze baseline binary + capture exact release instruction profile:**
   ```bash
   cp ./target/release/mycli /tmp/mycli_base
   cpu-xray discover --instructions --seconds 2 --warmup-seconds 0.5 --json \
     -- /tmp/mycli_base --bench /path/to/corpus.dat > results/base_profile.json

   # Inspect SIMD / dependency chains / blocking helpers on the hot release function
   cpu-xray analyze-simd --sampled-profile results/base_profile.json \
     --source src/parser.rs --function 'mycrate::parser::scan' --cpu local
   cpu-xray analyze-dependencies --sampled-profile results/base_profile.json \
     --source src/parser.rs --function 'mycrate::parser::scan' --cpu local
   ```

2. **Screen one or more rebuilt candidate binaries across multiple representative inputs via `experiment`:**
   Create `exp_manifest.json`:
   ```json
   {
     "version": 1,
     "fixed_work": true,
     "rounds": 5,
     "confirmation_rounds": 5,
     "wait_quiet_seconds": 30,
     "timeout_seconds": 30,
     "baseline": {
       "binary": "/tmp/mycli_base",
       "sources": ["src/parser.rs", "Cargo.toml"],
       "profile": "results/base_profile.json"
     },
     "candidates": [{
       "id": "simd-escape-scan",
       "hypothesis": "Branchless 16-byte NEON escape mask reduces branch mispredicts on dense strings.",
       "binary": "./target/release/mycli",
       "sources": ["src/parser.rs", "Cargo.toml"],
       "profile": "results/cand_profile.json"
     }],
     "cases": [
       {
         "id": "twitter-json",
         "input": "/path/to/twitter.json",
         "args": ["--mode", "bench", "--iters", "200", "{input}"],
         "verify_args": ["--mode", "verify-checksum", "{input}"],
         "parity_pattern": "^ok sha256=[0-9a-f]{64}$",
         "work": {"bytes_per_operation": 631515, "operations": 200}
       },
       {
         "id": "canada-json",
         "input": "/path/to/canada.json",
         "args": ["--mode", "bench", "--iters", "80", "{input}"],
         "verify_args": ["--mode", "verify-checksum", "{input}"],
         "parity_pattern": "^ok sha256=[0-9a-f]{64}$",
         "work": {"bytes_per_operation": 2251051, "operations": 80}
       }
     ]
   }
   ```
   ```bash
   # Freezes binaries/inputs, verifies checksum parity, runs A/A-controlled screening + fresh confirmation
   cpu-xray experiment exp_manifest.json --output results/exp_simd_escape

   # Compare verified release assembly/inline-frame changes between baseline and candidate
   cpu-xray compare-release --baseline results/base_profile.json --candidate results/cand_profile.json \
     --source src/parser.rs --function 'mycrate::parser::scan' --cpu local
   ```

3. **Quick two-binary check (before creating a full experiment matrix):**
   ```bash
   cpu-xray abba --fixed-work --rounds 5 --wait-quiet-seconds 60 --control \
     --base "/tmp/mycli_base --mode bench --iters 200 /path/to/twitter.json" \
     --cand "./target/release/mycli --mode bench --iters 200 /path/to/twitter.json"
   ```

---

## 7. Remaining Trust Boundaries & Optional Follow-Ups

### Explicit boundaries (by design)
- **No in-process sandbox:** Candidate C/C++ code shares the process address space with the harness and is trusted local code, not sandboxed against deliberate cheating via raw syscalls.
- **Self-seal threat model:** SHA-256 self-seals detect accidental drift and partial edits, not an attacker with write access to the sealed output directory.
- **Unfingerprinted `-l<lib>` host libraries:** Preprocessor `-MD` depfiles fingerprint headers, not host shared/static libraries resolved by `-l<name>`.
- **Autotune build scope:** `autotune --provenance` enforces target-source identity and entrypoint; synthetic compilation and `--build-cmd` still execute under their own toolchains.
- **Sequence timing scope:** Sequence replay measures isolated microbenchmark timing, not production scheduling; untracked globals, TLS, external heap writes, and multi-thread interleavings are outside coverage.

### Optional next steps
1. **Quiet-host live confirmation:** Run the `zstd` / `simdjson` cookbooks on a quiet host (`loadavg_1m` below threshold) to archive passing hardware-counter control receipts.
2. **`seal-compilation --from-compile-commands` + unhashed spec input convenience:** Generate `recipe.json` directly from `compile_commands.json` (already parsed in `c_context.py`) and auto-populate input `sha256`/`size` during `record_sequence` for unsealed specs.
3. **Multi-sequence corpus runner & repeatable CLI list flags:** Bounded directory/manifest runner over heterogeneous sealed sequences, plus repeatable `--candidate-source` / `--include-dir` / `--header` flags for paths containing commas.
