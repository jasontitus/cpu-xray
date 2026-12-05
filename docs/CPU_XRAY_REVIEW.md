# CPU-X-Ray — Code Review

**Date:** 2026-12-05
**Scope:** Full-tool review of `cpu_xray` (~12k lines: static IR/ASM analysis, `llvm-mca` compiler forensics, Apple PMU counters, memory-latency ladder, differential fuzzing, LLM optimization harness) plus `native/cpu_runner.c`, CLI, tests, skills, and docs.
**Method:** Read-only. Full test suite run; live probes of every subcommand; `diff-test` parity pass *and* fail on synthetic Rust fixtures; `c-harness` compare mode including a deliberately out-of-bounds candidate; `analyze` with the `llvm-mca` path on `lz4r-core`; live `discover` against `../lz4r/target/release/lz4r-bench spin`; direct read of `native/cpu_runner.c`. Claims in `README.md` and `docs/CPU_XRAY_CRITIQUE.md` were treated as unverified and checked against source. Line numbers pinned against the reviewed tree.

---

## Verdict

This is a genuinely ambitious, unusually honest tool. The core thesis — "never fabricate evidence" — is *mostly* real, and I verified it live. But it has one proven correctness bug that silently misdirects the LLM (its single most-consumed output), a CLI that leaks raw tracebacks, an autotuner that writes into the user's project tree non-atomically, and a macOS-only live-profiling stack that the README oversells as "macOS or Linux."

**Trustworthy for static analysis and as a research artifact; not yet safe to point `--apply-winner` at a real repo.**

## Evidence-backed triage

The original review below is retained as a historical record, including its reported probes and pre-fix line numbers. Source inspection confirms **25 findings as stated and 6 partially correct findings: 31 actionable items, 0 wholly dismissed**. “Partially correct” means a real gap exists, but the claimed failure, scope, or proposed remedy needs correction. This triage was recorded before implementation. All 31 items are now addressed by the corrections described below; verification and remaining limits follow the table.

| ID | Disposition | Evidence and correction |
|---|---|---|
| M1 | Confirmed | `ir_asm_analyzer` accumulates function-wide vector width before its loop filter; `cost_model` consumes it as loop width. Add independent `loop_max_simd_bits`, loop-scoped classification, and an explicit unclassified fallback. |
| M2 | Confirmed | The playbook names a flag absent from emitters. Use `STATIC_LOOP_BOUNDS_CHECKS`; label the old receipt historical rather than rewriting recorded evidence. |
| M3 | Confirmed | Empty CPU lists and missing response files escape CLI validation. Reject invalid arguments and catch expected input/environment errors, not arbitrary programming exceptions. |
| M4 | Partially correct | HTTP/transport/schema failures escape and prevent the final receipt. However, the loop stops immediately after acceptance, so “accepted turn 1 lost on turn 2” is unreachable; null content becomes an empty response downstream. Add bounded transient retries, response validation, and durable failure receipts. |
| M5 | Confirmed | Candidate evaluation writes the original file and relies on `finally`. Atomic replacement alone still leaves candidate code after SIGKILL: evaluate in an isolated workspace, then apply an accepted replacement atomically with an expected-content check. This is not a sandbox for untrusted build commands or a filesystem compare-and-swap against hostile writers. |
| M6 | Confirmed | The top compiling variant is emitted as a winner even without acceptance. Separate diagnostic selection from accepted winner fields. |
| M7 | Confirmed | Standalone compilation lacks project dependencies and copying one source directory loses topology. Use project build/test context as the compile authority; synthetic analysis remains optional evidence, not a veto on valid project builds. |
| M8 | Partially correct | Guards protect allocation capacity, not returned length. Writes after `RET` but before `OUT_CAP` are ABI-legal, not inherently OOB. Add baseline-supported exact-capacity probes; explicitly report unsupported probes rather than claiming general memory safety. |
| m1 | Confirmed | Capacity heuristics differ between phases and baseline lengths are insufficiently validated. Expose an explicit byte capacity, use one documented default, and distinguish insufficient baseline capacity from candidate corruption. A caller-supplied capacity must satisfy the API's own bound. |
| m2 | Partially correct | Linux lacks PMU/residency acceptance, but wall-clock ABBA, parity checks, and wall-time memory-ladder/streaming measurements are not macOS-only. Document capabilities individually instead of calling Linux “static + compile only.” |
| m3 | Confirmed | Timeouts escape several harness/profiler/sweep boundaries. Some compiler paths already catch them. Handle failures at each owned subprocess boundary, preserve role/phase, and continue independent variants. |
| m4 | Confirmed | C baseline verification can return `ok:true`; differential baseline failures can be attributed to the candidate. Validate and report the reference independently before comparison. |
| m5 | Confirmed | Timestamp/PC integer conversion can escape saved-trace import. Reject malformed imports explicitly; do not drop bad samples and inflate coverage. |
| m6 | Partially correct | Neoverse platform conflation and M5 topology/compiler identity are real. Zen 4's 8-core/5.4 GHz profile fits 7700X, not the review's assumed 7950X. M1/M2 SLC numbers are not established false; identify them as model assumptions. Source SKU facts separately from estimated microarchitecture parameters. |
| m7 | Confirmed | Rust rejects a foreign ISA before invoking the compiler. Use an actual Rust target triple; missing target libraries remain unavailable, never host-codegen substitution. |
| m8 | Confirmed | Recursive source globbing includes unused neighbors and misses external dependencies. Cache against compiler dep-info, including legitimate directories named `target`. |
| m9 | Confirmed | CLI extraction failures silently erase scoped invariants. Fail explicit scoped requests clearly. Full dossier fallback already has a visible warning; retain and clarify that separate contract. |
| m10 | Confirmed | Fuzzy matching and final local-host fallback can turn typos into confident wrong-target reports. Accept only known IDs/explicit aliases; unknown input fails closed. |
| m11 | Confirmed | The fixed test-runtime promise is contradicted by the reported compiler-backed run. Remove machine-dependent timing guarantees. |
| m12 | Confirmed | MCA chooses three different regions but emits one generic selection description. Expose the actual tier; non-cycle fallback may be diagnostic assembly simulation, not ranking-eligible loop evidence. |
| m13 | Confirmed | Textual replacement of `inp` can alter the function identifier. Construct calls with the intended argument instead of rewriting identifiers. |
| m14 | Confirmed | C's “mixed” input is noise while Rust uses structured text/noise. Share corpus generation across verification and timing. |
| m15 | Confirmed | The named CLI surfaces lack consumer-level output/status regressions. Add failure and successful-result contract coverage. |
| m16 | Partially correct | A missing-symbol negative test exists, but no scalar-loop/vector-prologue regression. Add that case, narrow-vector unclassified behavior, and a genuine vector-loop control. |
| n1 | Confirmed | Unsupported discovery flags are accepted but ignored. Reject mode-incompatible `--include-system` and explicitly supplied `--table`. |
| n2 | Confirmed | Unavailable analysis prints honest JSON but returns success. Preserve JSON and return status 2 when usable analysis is unavailable. |
| n3 | Partially correct | Empty CPU lists and the missing working-set override are real. Three versus two rounds is a legitimate precision/cost choice, not a bug; document it rather than forcing identical defaults. |
| n4 | Confirmed | Demo defaults overwrite a tracked receipt, hardcode target attribution, and omit missing-workload evidence. Use nontracked/user-selected output and report missing workload or source evidence explicitly. |
| n5 | Confirmed | C verification has six cases despite its seven-case claim. Include the empty case and expose exact case metadata. |
| n6 | Confirmed | V4 has no energy measurement but serializes numeric zero. Emit availability plus nullable energy; measured zero stays distinguishable. |
| n7 | Confirmed | Rename the local `serial_miss_Penalty` to the repository's snake_case convention. |

CPU fact sources used for m6: [AWS Graviton4](https://aws.amazon.com/blogs/aws/join-the-preview-for-new-memory-optimized-aws-graviton4-powered-amazon-ec2-instances-r8g/) (96 cores, 2 MiB L2 per core), [NVIDIA Grace](https://www.nvidia.com/en-us/data-center/grace-cpu-superchip/) (72 cores, distinct cache topology), and [Apple M5 Pro/Max](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/) (18-core M5 Max). These sources do not validate every modeled latency, width, MSHR count, or SLC capacity.

### Implementation and verification

**Initial implementation check: 192 scoped tests passed, no skips, in 24.173 seconds.**
This preceded the adversarial follow-up below. The command covers the changed
modules and their callers, not a full-suite or performance benchmark:

```bash
PYTHONPATH=src:tests python3 -m unittest \
  test_acceptance test_cli_review test_profile_review test_headless_review \
  test_compiler_evidence test_compiler_review test_autotune_review \
  test_harness_review test_instruction_cli test_trace_instructions \
  test_c_preprocessing test_rust_extraction_edges test_c_context_cli \
  test_sampling test_cpu_xray
```

- Compiler regressions cover scalar loops with wide prologues, 64-bit vectors,
  genuine loop vectors, all MCA selection tiers, dependency-cache invalidation,
  foreign Rust target availability, and compiler timeouts.
- CLI/trace regressions cover empty and unknown CPU lists, missing files,
  extraction errors, unavailable analysis status, numeric limits, incompatible
  discovery flags, malformed timestamps/PCs, and the four missing CLI surfaces.
- Application regressions cover rejected-winner reporting, project-context
  builds, isolated source/dependency topology and symlinks, candidate executable
  isolation, interrupted/timed-out evaluation, concurrent edits, and atomic
  mode-preserving application.
- Harness regressions execute C/Rust fixtures for seven regimes, explicit and
  inadequate capacities, baseline versus candidate faults, legal slack writes,
  exact-capacity overruns, larger valid roundtrip encodings, hanging candidates,
  reduction identifiers containing `inp`, and byte-identical cross-language
  verification/benchmark corpora.
- Headless/telemetry regressions cover bounded HTTP/transport retries,
  malformed/null responses, retained failure receipts, missing demo workload
  and source evidence, exact CPU identity, nullable energy, timeout process-group
  cleanup, and refusal to accept wall-only measurements.

The first integration run exposed an additional cause of m12: assembly branch
matching dropped the leading dot from `.LBB` targets, hiding real CFG cycles.
That parser bug was fixed; the final run retains the negative classifier tests.
An old instruction-import test also depended on silently ignored `--table`;
it now exercises the supported flags, with incompatible flags tested separately.

Limits remain explicit rather than “fixed” by invented evidence: Linux still
has no PMU/residency acceptance backend; canaries are not a memory-safety proof;
unsupported exact-capacity contracts remain unavailable; static CPU assumptions
are not measured specifications; workspace copying is not a security sandbox;
and optimistic final application is not a filesystem compare-and-swap against
uncooperative writers. Historical receipts were preserved, not regenerated or
rewritten to match new classifier output. No new lz4r timing claim is made here.

### Adversarial follow-up

A second review examined the complete pending change set and its callers rather
than relying on the initial green tests. Confirmed findings and corrections:

**Final verification:** the scoped command above ran **241 tests in 32.836s**:
240 passed and one POSIX wall-only backend test was skipped on Darwin. The
source-location regression exposed `/var` versus `/private/var` canonicalization;
absolute location selectors now resolve symlinks before matching.

In `lz4r`, `python3 -m unittest discover -s scripts -p test_render_benchmatrix.py`
passed all **14 tests**, and `cargo test -p lz4r-bench native_frames::tests` passed
all **3 tests** (empty/stored input, multiple updates/partial final block, and
corrupt/truncated frames with context recovery). The committed block report
reproduces byte-for-byte from its saved current/historical CSVs and provenance.
These are correctness checks, not new performance measurements; native-frame
tests use Cargo's default vendored LZ4, not the captured 1.11.1 benchmark build.

| Priority | Finding | Correction |
|---|---|---|
| P1 | Existing benchmark artifacts could survive a no-op build and be timed as the candidate. | Require fresh candidate artifacts, freeze the baseline before builds, and bind final application to evaluated source/dependency snapshots. |
| P1 | Dependency path rewriting, inherited build-output settings, and cached CMake paths could escape isolated project evaluation. | Preserve isolated dependencies, contain recognized build-output paths, and exclude incremental objects/CMake build caches; clean CMake configuration is required. Workspace copying remains explicitly not a sandbox. |
| P1 | Non-branch label operands could form false CFG cycles; fallback regions and stripped calls could produce misleading costs. | Build edges only from actual branches; distinguish complete straight-line functions, call-free cycles, cycles with calls, and non-ranking fallbacks. |
| P1 | Reduction benchmarks exercised offsets absent from verification; optimized inline C work could disappear; corpus mutation/truncation could change tested inputs. | Verify every timed offset, freeze bounded corpus inputs, and preserve timed output observability without adding a checksum to timings. |
| P1 | Roundtrip verification had unchecked destination slack. | Guard the verifier's output capacity and distinguish its failures. |
| P1 | Rust extraction preferred the largest duplicate definition and could unwrap an explicit wrapper to an unrelated same-named callee. | Reject ambiguous names/locations and preserve the requested definition rather than guessing call identity. |
| P1 | Interrupted or completed runners could leave descendants running; timeout cleanup could wait indefinitely on inherited pipes. | Clean up the owned process group on every exit without unbounded pipe draining. Deliberately detached sessions are outside this guarantee. |
| P1 | Headless endpoint selection could send another provider's environment credential, and redirects could forward authorization. | Select credentials for the chosen provider or explicit key variable; do not forward authorization on redirects. |
| P2 | Successful V6 accounting did not establish energy-counter support; absent memory-probe cycles appeared as zero. | Require actual energy capability and emit unavailable cycle latencies as null. |
| P2 | CLI host/probe and benchmark-execution failures could still return success. | Preserve JSON diagnostics but return status 2 for failed requested work; keep successful unaccepted measurements distinct. |
| P2 | Replacing a function could normalize unrelated CRLF lines and the final newline. | Preserve text outside the replaced span. |
| P2 | External Rust crate binaries were absent from source dep-info cache keys. | Disable persistent cache reuse when dependency search paths leave binary dependencies untracked. |
| P2 | Assembly call filtering could remove BMI instructions; multiline switches could lose CFG edges; division advice confused shifts with masks. | Correct instruction/terminator parsing and the arithmetic prescription. |
| P2 | The lz4r report renderer could attach hardcoded historical provenance to unrelated captures, and URL-escaped filenames leaked into reproduction commands. | Bind historical caveats to both captured executable hashes and decode filenames before shell quoting. |

The lz4r raw comparison measurements were retained unchanged. Static review found
no native-frame FFI safety defect; its allocation-cost comparison is now described
separately from fixed-buffer block timing.

---

## Verification basis

| Check | Result |
|---|---|
| Full test suite (`unittest discover -s tests`) | **180 tests, OK** (~14.5 s) |
| `diff-test` parity fail (bad candidate) | rc=2, `VALUE_MISMATCH`, all 7 regimes caught |
| `diff-test` parity pass (good candidate) | rc=0, real ABBA verdict emitted |
| `c-harness` compare, good candidate | rc=0, `byte_identical: true` |
| `c-harness` compare, off-by-one OOB write | **rc=0, `byte_identical: true` — PASSED (finding M8)** |
| `analyze` + `llvm-mca` on `lz4r-core` | MCA ran (apple-m2, IPC 2.7); loop selection hit fallback (finding m12) |
| `discover` live on `lz4r-bench spin` | 1032 samples, PMU IPC 4.988, P-core 100%, honest `COUNTER_SCOPE`/`SHORT_WORKLOAD` warnings; top hotspot = documented entry `decode_mapped_input::decode` @ 69.2% exclusive |
| `native/cpu_runner.c` exit-code / `ok` logic | Consistent; zero counters ⇒ `pmu_ok=false` ⇒ ABBA gate fails closed |

---

## Major — fix before trusting

### M1 · `max_simd_bits` is function-wide but consumed as a loop property → false regime + false prescription
*correctness bug, proven* · `src/cpu_xray/ir_asm_analyzer.py:567,578-581,590` · consumed at `src/cpu_xray/cost_model.py:247,261-264`

`ir_asm_analyzer.py:567,578-581` accumulates `max_simd` over **all** blocks *before* the loop-scope `continue` at `:590`. Every sibling field (`loop_vec_loads`, `loop_scalar_loads`, `swar_ctz_xor_ops`, …) is counted *after* that `continue`. But `cost_model.py:247,261-264` reads `max_simd_bits` as a loop fact: the catch-all branch asserts the loop "already uses N-bit wide operations."

A purely scalar loop with one wide instruction in the prologue/epilogue (an inlined `memcpy`, a `copy_from_slice`, a 128-bit constant fold) is classified `SIMD_OR_MEMORY_BANDWIDTH_BOUND`, the `SCALAR_UNVECTORIZED_LOOP` flag is suppressed, and the tool tells the LLM the loop is already vectorized — the exact opposite of the truth.

Aggravated by `ir_asm_analyzer.py:1153` (any aarch64 SIMD instruction anywhere in the function forces ≥128) and `:1133` (a "vectorized" verdict gated on the same function-wide value). This is the tool's highest-leverage output and it feeds the LLM verbatim.

*Fix:* track a loop-scoped `max_simd_in_loop` alongside the function-wide one, use it for regime classification, and add a `>= 128` precondition to the catch-all so unclassifiable loops fall through to an explicit `UNCLASSIFIED`.

### M2 · `REGIME_PLAYBOOK.md` tells the agent to grep for a flag the tool cannot emit
*claim-vs-reality gap* · `skills/cpu-xray/references/REGIME_PLAYBOOK.md` §3 · `src/cpu_xray/cost_model.py:146` · `docs/receipts/lz4r_xray_live_receipt.json`

The rename `HOT_LOOP_BOUNDS_CHECKS` → `STATIC_LOOP_BOUNDS_CHECKS` never propagated. `cost_model.py:146` is the only emitter and produces `STATIC_LOOP_BOUNDS_CHECKS`. A repo-wide grep finds **0** occurrences of `HOT_LOOP_BOUNDS_CHECKS` in `src/`, but the playbook's §3 regime signature still names it, and the committed receipt contains the stale string ×4 — a pre-rename artifact that now reads as ground truth.

The playbook is the document an installing agent is told to follow, and its §3 signature is a *grep target*: an agent following it concludes bounds-check evidence is absent when it is present under the new name. (Every other field/flag name in the playbook was cross-checked against `src/` and resolves; this mismatch is isolated.)

### M3 · Unvalidated CLI input escapes as a raw traceback with exit 1
*robustness* · `src/cpu_xray/cli.py:596-603` · triggers at `:283,303` and `:389,404,428`

`main()` catches exactly one exception type (`CPreprocessingError`). Confirmed escapes:
- `dossier --cpus ""` → uncaught `IndexError` (`:283` parses to `[]`, `:303` indexes `cpus[0]`).
- `autotune --response /missing.md` → uncaught `FileNotFoundError`.

The same bad input is handled three different ways across subcommands (`prompt --cpus ""` silently defaults to `local`), and exit 1 collides with the 0/2 contract the rest of the CLI honors (`diff_test`, `abba`, `c_harness` all map failure to 2).

*Fix:* reject empty `--cpus` at parse time; widen `main()` to a bounded `except Exception` that prints `Error: …` and returns 2.

### M4 · The headless LLM loop has zero error handling around its only network call
*robustness* · `benchmarks/run_llm_optimize.py:50-77`

Bare `urllib.request.urlopen` + `body["choices"][0]["message"]["content"]`. No `try`, no retry/backoff, no status check. `urlopen` raises `HTTPError` on 429/5xx and `URLError` on refusal; the return line raises `KeyError`/`IndexError`/`TypeError` on an error-shaped body or `content: null`. One transient 429 on turn 2 aborts the entire multi-turn run and discards every accepted candidate found on turn 1 — including the `best_report` that `--apply-winner` would splice.

Win *verification* is strict (see strengths), so the failure mode is "loses verified work," not "applies unverified work."

### M5 · Autotuner splice mode writes candidate code directly into the user's project tree, non-atomically
*design/robustness* · `src/cpu_xray/autotuner.py:543-589`

Splice mode does `target_file.write_text(...)` on the original file, restoring a backup in `finally`. The docstring claims a "guarded copy/checkout," but there is no temp-file + `os.replace`, so a crash mid-write can truncate/splice the user's file, and SIGKILL is not handled.

*Fix:* write to a temp file in the same directory and `os.replace` it into place.

### M6 · When nothing is accepted, `chosen_winner` is the top statically-ranked variant regardless of parity
*correctness* · `src/cpu_xray/autotuner.py:595`

`chosen_winner = ordered_compiling[0]` — a variant whose parity may be `None`/`False`. The report is fail-closed, but `winning_code` is still emitted. `--apply-winner` does re-check the gate at splice time, but the emitted winner is misleading.

### M7 · Gate A cannot compile real crates — it splices into a whole file and compiles standalone with plain `rustc`/`clang`
*design limitation* · `src/cpu_xray/autotuner.py` (Gate A)

No crate dependencies are available, so any function referencing other modules fails Gate A. It works for `lz4r-core` (no_std, self-contained) but not for a typical multi-file crate. Multi-file `copytree` copies only the containing directory, breaking `#[path = "../..."]`.

### M8 · `c-harness` compare mode cannot detect output overwrites that stay within `OUT_CAP`
*correctness gap, proven live* · `src/cpu_xray/c_harness.py:92-97` (digest), `:70-81` (canaries)

The output digest covers only `OUT[0..RET]`, and the canaries guard the `OUT_CAP` allocation boundary — not the logical `n` region. A candidate with an off-by-one OOB write (`for i <= n`) passed compare mode with `byte_identical: true`, `parity_passed: true`.

`diff_tester`'s Rust driver *does* have an exact-size-slice + adjacent-canary test that catches writes past the reference length; `c-harness` has no equivalent. So the most common C bug class (off-by-one / sentinel write a few bytes past the reference) slips through. Writing within `OUT_CAP` is ABI-legal, so this is a rigor asymmetry rather than a false claim — but it is the wrong default for a memory-safety gate.

---

## Minor — worth fixing

| # | Finding | Where | Class |
|---|---|---|---|
| m1 | **Hardcoded output-capacity assumption**: `OUT_CAP = IN_LEN*2+1024/4096` (c_harness), `*2+64/*2+128` (diff_tester). An API expanding >2× → heap overflow → false `CANARY_OOB` blaming the library. (LZ4's `compressBound` is safe.) | `c_harness.py`, `diff_tester.py` | robustness |
| m2 | **macOS-only live profiling vs README "macOS or Linux"**: the whole PMU/memory-ladder stack is `proc_pid_rusage` (Apple). Linux `#else` returns a zeroed struct → `pmu_counters_available:false` → `accepts_optimization` requires `pmu_ok` → **no candidate can ever be verified on Linux; `--apply-winner` can never fire.** | `cpu_runner.c:105-107,133,166-175`; `README.md:50` | claim-vs-reality |
| m3 | **Unhandled `subprocess.TimeoutExpired`** across profiler/autotuner/diff_tester/c_context/c_harness. In autotuner standalone mode one hanging candidate aborts the whole sweep. | multiple | robustness |
| m4 | **Baseline-vs-candidate failure misattribution**: `c_harness.py:350-359` sets `parity_passed=False` but `ok=True` on a *baseline* verify failure; diff_tester blames a capacity-overflow panic on the candidate. | `c_harness.py`, `diff_tester.py` | correctness |
| m5 | **Uncaught `ValueError`** in trace parsing: `int(timestamp.text)` (`:52`), `int(pc_element.text, 0)` (`:192`) raise on malformed XML; `parse_instruction_trace` catches only `(OSError, RuntimeError, SubprocessError, ET.ParseError)`. | `trace_instructions.py` | robustness |
| m6 | **Suspect/unverified CPU profile data**: `neoverse_v2` p_cores=64 labeled "AWS Graviton4 / NVIDIA Grace" (Grace=72, Graviton4 possibly 96); `amd_zen4` peak_ghz=5.40 vs 7950X's 5.7; `m5_max` reuses `apple_m4` uarch/`llvm_mcpu`; unverified M1 `l3_or_slc_mb=8.0`, M2 Max SLC 48MB. | `cpu_profiles.py` | claim-vs-reality |
| m7 | **Rust cross-ISA analysis is blocked**: `RuntimeError` if `is_rust and prof.isa != local`. C works via `clang -target-cpu`; Rust can't analyze for a foreign ISA — a real gap for an x86-targeting tool. | `ir_asm_analyzer.py:~226` | claim-vs-reality |
| m8 | **`dependency_paths` is a directory glob, not compiler deps**: `rglob("*.rs")` under the entry's parent. Over-broad provenance (confirmed: unrelated `/tmp` files listed), cache over-invalidation + O(n) re-reads, and `"target" not in p.parts` excludes legitimate dirs named `target`. No test pins it. | `ir_asm_analyzer.py:269,278,280` | provenance |
| m9 | **Bare `except Exception: pass` silently downgrades chunk-scoped evidence to whole-crate** with `working_set_kb` left at the 32.0 default and no indication in the report. | `cli.py:265-267,297-299,328-330` | correctness |
| m10 | **`--cpu` with an unrecognized name silently resolves to the local host** and reports confidently (fuzzy cascade ends in `return CPU_PROFILES[detect_local_cpu_id()]`). `--cpu m2x_max` == `--cpu m2_max`, no notice. | `cpu_profiles.py:409-426` | design |
| m11 | **README test-suite runtime claim off by ~3.6×**: "<4s" vs measured ~14.5 s (it shells out to real `rustc`/`clang`/`llvm-mca`). | `README.md` | claim-vs-reality |
| m12 | **`llvm-mca` loop selection can simulate a non-representative block.** Three-tier fallback (CFG cycle → cluster blocks → straight-line concat of *all* blocks, `:950-952`); `selection_method` is a static string that never says which tier fired. On the flagship `decompress_block_into` the preview was function *prologue* (`add x8, sp, #16`…), i.e. the fallback fired, yet its IPC/stall numbers feed regime classification. Disclosed as "not measured hotness," but the disclosure is generic. | `ir_asm_analyzer.py:830-952` | design |
| m13 | **`bench_loop` byte_reduce corrupts names containing "inp"**: `call_expr.replace('inp','slice')` mangles e.g. `inp_func`/`print_…` → COMPILE_ERROR (fail-closed, but silent). | `diff_tester.py` | correctness |
| m14 | **Cross-language corpus divergence**: Rust `mixed_text_and_noise_521b` (structured, ~62.5% LZ-like) vs C `mix521` (pure LCG noise). ABBA speedups measured on different byte distributions may not reflect real LZ workloads. | `diff_tester.py` | design |
| m15 | **No CLI-level tests for `host-status`, `diff-test`, `abba`, `c-harness`** (0 each) — exactly the argparse-wiring layer where M3 lives, which is why `--cpus ""` survives a 180-test suite. | `tests/`, `cli.py` | test gap |
| m16 | **Regime classifier tested only in the positive direction** — never asserts a scalar loop is *not* bandwidth-bound. This is precisely why M1 passes CI. One negative assertion would have caught it. | `tests/test_cpu_xray.py:197-251` | test gap |

---

## Nit

- **n1** · `discover` accepts `--include-system`/`--table` and silently ignores them on some paths (fail-*open*, unlike the rest of `cmd_discover`). `cli.py:55-67,93-104`.
- **n2** · `cmd_analyze` exits **0** when it produced no usable evidence (`available:false`, null cycle estimate) — the JSON is honest, the exit code isn't. `cli.py:279`.
- **n3** · Reference harness diverges from the CLI it mirrors: omits `working_set_kb` (`:106`), `--rounds` defaults 3 vs CLI's 2 (`:98`), re-introduces the `cpus[0]` indexing (`:172`).
- **n4** · `demo_lz4r_xray.py` writes its receipt into the repo's tracked `docs/receipts/` tree (how M2's stale strings got there), hardcodes discovered function names, and silently skips its live section when `../lz4r` is absent.
- **n5** · `c_harness` docstring says "7 canary-guarded edge-case regimes"; verify mode has **6** (no `empty_0b`). diff_tester has 7.
- **n6** · `cpu_runner.c` V4 fallback emits `"energy_nj":0` — Python can't distinguish "no energy data" from "zero energy."
- **n7** · `serial_miss_Penalty` camelCase in an otherwise snake_case codebase. `cost_model.py:~209`.

---

## Cross-cutting themes

1. **Output-capacity assumptions** (m1, M8): both differential harnesses assume output ≤ 2× input. Fine for LZ4, a latent heap-overflow / false-`CANARY_OOB` generator for anything else.
2. **Unhandled `TimeoutExpired`** (m3): a recurring pattern; the autotuner case is the most user-visible (one hang kills a sweep).
3. **Baseline-vs-candidate misattribution** (m4): failures in the reference are blamed on the candidate — the opposite of what an optimizer needs to know.
4. **Docstring/claim drift** (M2, m2, m6, m7, m11, n5): the code is more careful than its docs in some places, less careful in others. The anti-fabrication thesis applies to the *docs* too.
5. **macOS-only live stack** (m2): the headline "live profiling + verified acceptance" is a Mac feature; the README should say "macOS (full); Linux (static + compile only)."

---

## What it does well

- **The acceptance gate is the strongest thing in the repo.** `accepts_optimization` (`profiler.py:135-149`) is a single conjunctive fail-closed predicate — verified parity, `ok`, `fixed_work`, `VERIFIED_FASTER`, PMU validity, known residency, `0.90 ≤ min_pcore_share ≤ 1.0`, `0 ≤ noise_cv_pct ≤ 8.0`, `quiet_for_timing` — and it is tested across 40 subtests asserting *both* spliced file contents and exit code. The harness re-checks the gate at splice time rather than trusting the sweep. This is the right instinct for the one place a false positive is costly.
- **Evidence discipline is real, not aspirational.** `analyze` on an unresolvable symbol returns `available:false` with a null estimate rather than a plausible number; MCA model-identity is pinned fail-closed (`test_unsupported_mca_never_impersonates_requested_model`); the cost model refuses to blend simulated and static numbers across mismatched `-mcpu`. `cpu_runner.c`'s exit-code/`ok` logic is consistent (no spurious `EXEC_FAILED`), and zero counters ⇒ `pmu_ok=false` ⇒ the ABBA gate fails closed.
- **`sampled_code.py` and `trace_instructions.py` are the highest-quality modules**: thorough Mach-O bounds checks, UUID-not-filename dSYM matching, return-PC validated against the *decoded* call instruction, strict typed-JSON validation, honest sampling accounting (missing samples in denominator-not-numerator + warning). Fail-closed throughout.
- **`c_context.py` is mostly positive**: honest `production_equivalent: False` provenance, compiler whitelist, rejects shell expansion/`@response`, fail-closed `canonical_cpu`.
- **The 180-test suite is built around proving things fail closed**, not happy paths.
- **Packaging is correct and the Python 3.9 floor is honest** (all submodules checked for `match`/`tomllib`/`StrEnum`/PEP-604). The README CPU-profile table is accurate for all 9 profiles and aliases.
- **It actually works end-to-end.** Live `discover` on `lz4r-bench spin` produced 1032 samples, PMU telemetry (IPC 4.988, P-core 100%), symbolized hotspots with Amdahl bounds, and honest `COUNTER_SCOPE`/`SHORT_WORKLOAD` warnings — with the top hotspot being exactly the documented entry, `decode_mapped_input::decode`, at 69.2% exclusive. `diff-test` correctly returned rc=2 with `VALUE_MISMATCH` across all 7 regimes on a bad candidate, and rc=0 with a real ABBA verdict on a good one. `llvm-mca` runs and produces IPC/stall numbers.

---

## Recommended fix order

1. **M1** — false regime silently misdirects the LLM (the tool's core output).
2. **M3** — traceback escapes break the documented contract.
3. **M8 + m1** — the memory-safety gate has a proven hole and a latent overflow.
4. **M5 / M6 / M7** — make `--apply-winner` safe to point at a real repo.
5. **M2** — playbook grep target.
6. **m2** — README Linux claim.
7. **m15 / m16** — add the negative + CLI-wiring tests that would have caught M1/M3.
8. The rest.

The tool's instincts are right and its best modules are excellent. The gap between "impressive research artifact" and "safe to automate against" is exactly the list above — and most of it is a few days of careful work, not a redesign.