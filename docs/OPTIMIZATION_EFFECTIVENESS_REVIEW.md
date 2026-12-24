# CPU X-Ray — Review: how good is it at optimizing code, and how to make it better

[Implementation follow-up and reproduction steps](OPTIMIZATION_EFFECTIVENESS_FOLLOWUP.md)

**Date:** 2026-12-18
**Reviewed tree:** `c2352de`
**Host:** Apple M1 Ultra, macOS (Darwin arm64), Homebrew LLVM at `/opt/homebrew/opt/llvm/bin` (not on `PATH`), no Valgrind. The machine was shared with other work during the review, which matters for the timing results below.

This review asks a narrower question than the earlier ones
([`CPU_XRAY_REVIEW.md`](CPU_XRAY_REVIEW.md), [`CPU_XRAY_CRITIQUE.md`](CPU_XRAY_CRITIQUE.md),
[`EFFECTIVENESS_PLAN.md`](EFFECTIVENESS_PLAN.md)): not "is the evidence honest?" but
"does the tool lead an agent to a real speedup, and what stops it?" Findings those
documents list as fixed are not repeated unless the fix is incomplete.

---

## Verdict

The measurement and safety side is strong: fail-closed acceptance, frozen
baselines, parity before timing, session locking, careful revert, and honest
"hypothesis, not measured" wording. The part that decides whether an agent
*finds* a speedup, the diagnosis and advice in the brief, is weak outside
LZ4-style codecs. On the five known-speedup corpus cases no dossier named the
known fix. Separately, the hardware acceptance gate discards large wins on a
busy host and (reviewer-reported) accepts noise a few percent of the time at
moderate noise.

Improving optimization ability means fixing the advice path and the hardware
gate's noise handling. More provenance machinery will not move it.

---

## Method and evidence labels

1. Read `README.md`, the three earlier review/plan documents, the skill and
   playbook, then the classifier (`cost_model.py`), brief rendering and
   diagnosis (`autopilot.py`), and the ABBA gate (`profiler.py`).
2. Ran the full suite: `PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"`.
3. Dogfooded `hunt` then `iterate` on `benchmarks/known_speedups/column_major`.
4. Three independent reviewers each took one slice (measurement and acceptance
   loop; diagnosis and advice; LLM loop and verification harnesses), with
   instructions to verify claims against code and run small local experiments.

Every finding carries one of these labels:

| Label | Meaning |
|---|---|
| **Observed** | I ran it and saw the result. |
| **Code-confirmed** | I read the cited code and it does what the finding says; not executed by me. |
| **Reviewer-run** | A reviewer ran an experiment; I did not repeat it. |
| **Reviewer-read** | A reviewer concluded it from reading code; neither of us executed it. |

Line numbers are pinned to `c2352de`.

### Test suite

921 tests in 467 s: **920 passed, 1 failed, 58 skipped** (Observed).

The failure is `test_hunt_lifecycle_incumbent_promotion_shell_verify_and_live_abba`
(`tests/test_autopilot.py:323`): `assertGreater(live["wall_speedup"], 1.5)` got
`1.497`. It is a live-timing threshold that tripped while the machine was
loaded, not a logic error. It is still a defect in the test: a hard `> 1.5`
on a measured ratio will fail again on any busy host or CI runner. Widen the
margin of the fixture (make the candidate several times faster) or assert on
the verdict instead of a point ratio.

---

## Dogfood: `column_major`

`sum_matrix` sums a 4096×4096 `uint32_t` matrix (64 MiB) by column. The known
fix is loop interchange. Built with `clang -O2 -g`.

### 1. The brief pointed away from the fix (Observed)

`hunt` took 8.5 s, ranked `sum_matrix` first at 100% and extracted the right
source. It also measured and printed the decisive fact:

```
wall 1791.22 ms, cycles 2,681,098,950, instructions 600,234,179, IPC 0.224
```

An IPC of 0.224 on an 8-wide core is a memory-bound signature. The brief then
said:

```
Modeled regime: SCALAR_PORT_OR_MISSED_SIMD_BOUND
Static regime: SCALAR_PORT_OR_MISSED_SIMD_BOUND | flags: none | top advice: Vectorize the
scalar loop across 128-bit SIMD lanes (`chunks_exact` autovectorization or `NEON`
intrinsics) and unroll 2-4 accumulators to saturate all vector pipes.
```

and the guardrails said:

```
1. Edge-Case Correctness First: Preserve exact function signature and handle `0`-byte,
sub-vector (`1..15`B), non-multiple prime tails, and overlapping RLE offsets
(`offset < 16`) cleanly. Cache budget: `128 KiB L1D` (4c), `12288 KiB L2` (17c).
```

Three separate problems are visible in that one brief:

- The regime ignores the measured IPC and assumes a 32 KiB working set.
- `chunks_exact` is a Rust idiom offered for a C file.
- "Overlapping RLE offsets" is LZ4 decoder language attached to a matrix sum.

An agent that follows the brief vectorizes a loop whose cost is one cache miss
per element.

### 2. A roughly 13x fix was refused twice without being measured (Observed)

Timed by hand (`/usr/bin/time -p`, two runs each): baseline 1.91 s and 2.07 s,
fix 0.15 s and 0.06 s.

`iterate --rounds 5 --revert-on-reject --promote` with the fix applied:

| Run | Verdict | Detail | Cost |
|---|---|---|---|
| 1 | `CONTROL_FAILED` | `AA_CONTROL_FAILED(before, verdict=NOISY_OR_ECORE_DRIFT, wall=0.9968, cycles=0.9966, cv=8.15%)`; "Candidate was not measured" | 57 s |
| 2 | `CONTROL_FAILED` | same, `cv=79.47%` | about 60 s |

Both times the edit was reverted. Run 1's A/A ratios were within 0.4% of 1.0;
it failed only because the sample CV was 8.15% against a 5% cap. The load came
from other sessions on the machine, which is the normal condition when a
coding agent is driving the tool: the agent, its builds and its tests are
running on the same host.

A gate that cannot tell a 13x change from noise at 8% CV is asking the wrong
question. The CPU-time tier already asks the right one (see finding G1).

---

## Findings: diagnosis and advice

These decide whether the agent's first hypothesis is any good.

### D1. Measured evidence never reaches the classifier — HIGH (Code-confirmed, Observed)

`evaluate_cpu_cost(static_prof, cpu, working_set_kb, …)` (`cost_model.py:87`)
takes only static inputs. `hunt` calls it with `working_set_kb=ws_kb or 32.0`
(`autopilot.py:1339-1341`), where `ws_kb` comes only from static table
footprints in the extracted chunk. Heap data therefore defaults to 32 KiB and
`L1D_RESIDENT`.

Collected but unused by the regime decision: whole-process IPC, peak RSS and
page faults, per-line sample weights, library-time share, and Cachegrind miss
counts. The 12% mispredict rate (`cost_model.py:273`) and 0.35 overlap factor
(`:266`) are assumed even when measurements exist.

*Fix:* give `evaluate_cpu_cost` an optional `measured` argument that can
override or veto the static guess. Minimum useful set: IPC (below about 1.0 on
a wide core, do not emit a port/SIMD regime), peak RSS versus cache sizes,
share of samples in the selected loop, share of time in libc. When the working
set is unknown, say "unknown" and skip the tier instead of assuming 32 KiB.

### D2. Prescriptions and guardrails are hard-coded LZ4 text — HIGH (Code-confirmed, Observed)

`cost_model.py:284-299` and `:372` emit fixed strings: "`hash4` alongside
`hash8`", "16B fixed wildcopy when `lit_len < 15 && match_len < 15`", "smaller
`HASH_LOG`", "overlapping RLE offsets (`offset < 16`)". `evaluate_cpu_cost` and
`render_turn1_guardrails` both accept a `family` parameter and never read it.
Every `hunt` brief gets the RLE guardrail through `autopilot.py:1320`.

The non-`forbid_unsafe` scalar prescription (`:312`) names `chunks_exact`
regardless of language.

*Fix:* choose prescription text from the evidence that fired (register-carried
reduction, pointer chase, dependent gather, cursor chain) and the source
language. Gate codec wording on `family`. Derive turn-1 edge cases from the
function signature.

### D3. The bottlenecks that dominate real code have no regime — HIGH (Reviewer-run)

The classifier covers five microarchitectural regimes. Dossiers on all five
corpus cases:

| Corpus case | Known fix | Regime emitted | Top prescription emitted |
|---|---|---|---|
| `quadratic_distinct` | sort, O(n log n) | `BRANCH_MISPREDICT_OR_BOUNDS_BOUND` | "16B fixed wildcopy when `lit_len < 15 && match_len < 15`" |
| `strlen_loop` | hoist `strlen` | `CAPACITY_ONLY_UNAVAILABLE_TARGET_EVIDENCE` | "obtain matching function codegen and CPU model" |
| `column_major` | loop interchange | `SCALAR_PORT_OR_MISSED_SIMD_BOUND`, `L1D_RESIDENT` | "Vectorize the scalar loop across 128-bit SIMD lanes" |
| `invariant_call` | cache result in caller | `SERIAL_DEPENDENCY_LATENCY_BOUND` | "issue independent hash/bucket loads (`hash4` alongside `hash8`)" |
| `small_redundant_pass` | drop redundant call in caller | same | same |

None names the fix. Missing: algorithmic complexity, loop-invariant or
redundant calls, allocation churn, libc and formatting time, access order and
data layout, caller-level redundancy. `hypotheses.py:24` already defines
`redundant_pass`, `allocation`, `copy`, `layout` and `algorithm` families, but
nothing connects the classifier to them.

*Fix:* add static detectors that map to those families: a call in a loop whose
arguments are loop-invariant; `malloc`/`free`/`memcpy`/`snprintf` callees in a
loop; a nested loop over the same array; a GEP stride much larger than the
load width or the cache line.

### D4. Loops containing calls get no advice, and the asm preview hides the call — HIGH (Reviewer-run)

`cost_model.py:145-166` returns early when the MCA selection is
`cfg_cycle_with_calls`, before the `NON_INLINED_CALLS_IN_LOOP` flag at `:217`,
so that flag is unreachable whenever the call is in the selected cycle.
`ir_asm_analyzer.py:809` counts calls but drops callee names, and
`_sanitize_mca_insns` (`:1005`) strips `bl`. For `upcase` the preview reads
`mov x0, x19 ; cmp x20, x0` with the `strlen` call removed.

*Fix:* before the early return, emit `CALLS_IN_LOOP(strlen, toupper)` with
names and a prescription to hoist, inline or batch. Keep call instructions in
the preview.

### D5. "Random access" is inferred from any multiply — HIGH (Reviewer-run)

`is_random_or_chained` (`cost_model.py:221-227`) is true when
`loop_mul_hash_ops > 0`, and there is no stride analysis. A sequential
`s += a[i]*k` with a large `--working-set-kb` becomes
`CACHE_OR_DRAM_LATENCY_BOUND … hoist hash/table lookups, smaller HASH_LOG`,
although that stream is prefetch-friendly. `sum_matrix` with
`--working-set-kb 65536` reaches the cache regime only because it contains a
multiply, and still gets hash-table advice.

*Fix:* classify each load's address as induction × constant (report stride
against line size), loaded value (gather or chase), or hash. Only the last two
are random. A constant stride larger than a cache line is its own finding and
is exactly the `column_major` diagnosis.

### D6. MCA region selection prefers the outer loop — HIGH (Reviewer-run)

`ir_asm_analyzer.py:1015-1030` scales loops of five instructions or fewer by
0.25, and `:1122-1158` ranks clusters by size, so an outer loop beats its
inner loop. For `count_distinct` the modelled "cycle" is one outer plus one
inner iteration; the four-instruction O(n²) inner loop is not what is
simulated. This is the earlier sub-loop misselection fix overcorrecting.

*Fix:* select innermost-first, or by sample weight when a sampled profile
exists. Report per-loop results instead of one winner.

### D7. Branch regime counts latches; loop metrics are pooled — MEDIUM (Reviewer-run)

`cost_model.py:246-249` and `:294` count every conditional branch in every
loop. The cycle penalty subtracts latches (`:272`) but the regime decision
does not. Three sequential predictable scan loops classify as
`BRANCH_MISPREDICT_OR_BOUNDS_BOUND`. All loop metrics are pooled across the
function, and `loop_max_simd_bits` is a maximum over any loop.

*Fix:* keep metrics per loop, exclude latch and exit branches, and do not say
"unpredictable" without measured misses.

### D8. Vectorization remarks leak from other functions — MEDIUM (Reviewer-run)

`ir_asm_analyzer.py:1455-1459` filters remarks by filename only. The
`sum_matrix` dossier shows "vectorized loop (width 4, interleaved 4)" for a
line in `main`, next to `loop_max_simd=0b`.

*Fix:* keep only remarks whose line falls inside the function's span.

### D9. Prompts omit what a performance engineer wants — MEDIUM (Reviewer-run, Observed)

Missing from briefs and dossiers:

- per-line sample percentages, and the hot loop's actual assembly;
- callers and call counts (two corpus cases are fixed in the caller);
- trip counts and input sizes;
- struct layouts beyond structs named in the body.

Noise that could go: four lines of `clang -v` provenance, a 90-word
assumptions paragraph repeated per CPU, and "Hot Inlined Helpers"
(`hotspot.py:1813`), which lists any callee of 35 lines or fewer with no
hotness evidence.

The `prompt --lean` output contract requires "ONE drop-in replacement
function" plus `XRAY_TILE` constants, which rules out caller-level and
algorithmic fixes (see L3).

### D10. Wrong or shaky microarchitecture facts — MEDIUM

- **`vcmeqq_u8` does not exist** (Code-confirmed; zero hits in Homebrew
  clang's `arm_neon.h`). The intrinsic is `vceqq_u8`. It appears at
  `cpu_profiles.py:753`, `:765` and `skills/cpu-xray/references/REGIME_PLAYBOOK.md:54`.
  A model copying it gets a compile error.
- **Apple `-mcpu` values use LLVM's Cyclone scheduling model** (Reviewer-run):
  `llvm-mca -mcpu=apple-m2` reports `CyUnit*` resources and dispatch width 6
  while the profile says 8-wide. The 1.65 stall threshold and `est_cyc`
  inherit that. The caveat is attached only to `m5_max`.
- Reviewer-read, not verified: `CSSC` listed for `m4_pro`/`m5_max`;
  `decode_width` mixing decode and rename widths across Zen generations;
  `simd_target` returning `AVX512F` for byte work that needs `AVX512BW`;
  Zen 4's double-pumped 512-bit operations described as 512-bit lanes.
- The playbook's regime signatures have drifted from the code (section 1's
  "while L1D_RESIDENT" and section 5's "dep_stall <= 1.25x" are not conditions
  in `cost_model.py`).

Thresholds with no calibration: 0.85 cache fill, 1.65 stall ratio, at least 4
branches and more than 2× selects, 12% miss rate, 0.35 overlap factor, at
least 6 stack operations.

### D11. Extraction coverage — MEDIUM

- **C++ covers only plain free functions** (Reviewer-run): class and struct
  bodies are skipped whole (`hotspot.py:1040-1116`), so in-class methods,
  template methods, `const noexcept` out-of-line methods, trailing-return
  functions and `operator()` are not indexed. `.cxx/.hh/.hxx/.m/.mm` are not
  indexed.
- **Rust indexing stops at the first `#[cfg(test)]`** (Code-confirmed,
  `hotspot.py:1281-1286`): the regex matches any line-start `#[cfg(test)]`,
  not only `mod tests`, so a `#[cfg(test)] use …;` near the top of a file
  hides every function below it. Trait-impl methods and `macro_rules!`
  functions are also missed (Reviewer-run).
- *Fix:* take function spans from clang's `-ast-dump=json` or DWARF
  `decl_line` ranges; the tool already compiles the translation unit. For
  Rust, track `impl X for Y` scopes and cut only the test module's block.

### D12. Local CPU detection matches five exact Apple brand strings — MEDIUM (Code-confirmed)

`cpu_profiles.py:606-610` maps only `apple m1`, `apple m1 ultra`,
`apple m2 max`, `apple m4 pro` and `apple m5 max`. M1 Pro/Max, M2, M2 Pro, M3
and M4/M4 Max raise `Unsupported local CPU`. In `hunt`, `autopilot.py:1324`
swallows that with `except Exception: pass`, so guardrails vanish silently.

*Fix:* map by family prefix and read cache sizes from
`sysctl hw.perflevel0.*`, as the Linux path does with sysfs.

---

## Findings: measurement and acceptance

### G1. The hardware gate vetoes on noise instead of raising the bar — HIGH (Observed, Code-confirmed)

A/A controls must satisfy CV ≤ 5% and both ratios within [0.98, 1.02]
(`profiler.py:1225-1231`); if not, the candidate is never measured (`:1268`).
The main run is `NOISY_OR_ECORE_DRIFT` when the host is not quiet or CV > 8%
(`:1400`), and `accepts_optimization` repeats the 8% cap (`:368`). None of
these depends on effect size.

The CPU-time tier was redesigned away from this exact pattern. From
`EFFECTIVENESS_PLAN.md` P1.3: "using A/A 'interval excludes 1.0' as a veto
rejected a real 12× win in the dogfood", and the fix was to charge drift to the
candidate by raising the required lower bound. The hardware tier, the only
tier reachable on macOS, never got that change. The dogfood above reproduces
the same loss.

*Fix:* judge cycles and wall with the Student-t paired interval and require
`lower ≥ max(threshold, 1 + A/A t-resolution)`. Keep a sanity cap on A/A
resolution (the CPU tier uses 25%) instead of a 5% CV veto. Always measure the
candidate; if the gate cannot pass, report the interval so the agent learns
"13x ± a lot" instead of nothing.

### G2. The hardware gate is also too loose at moderate noise — HIGH (Reviewer-run)

The gate is a ratio of medians (cycles ≥ 1.02, wall ≥ 1.01) plus a
percentile-bootstrap lower bound above 1 at n=5. Design review 1 called that
bootstrap a blocker (it under-covers at n=5) and replaced it for the CPU-time
tier only.

Stubbed Monte Carlo through the real `run_abba_comparison` and gates,
identical binaries, i.i.d. lognormal noise, default 5 rounds with controls:

| Per-sample noise | False `ACCEPTED` | Controls passed |
|---|---|---|
| 1% | 0/200 | 100% |
| 2% | 7/200 (3.5%) | 89% |
| 3% | 9/200 (4.5%) | 65% |
| 4% | 2/200 (1.0%) | 26% |

At 2–3% noise a 10-iteration agent loop has roughly a one-in-three chance of
one false promotion. The same change as G1 fixes this; default to 6 rounds.

### G3. The rejection diagnosis tells the agent to revert a real win — HIGH (Reviewer-run, Code-confirmed)

`_diagnose_iteration` ends in a catch-all (`autopilot.py:1564`):
`"Cycle regression ({ratio}x): revert and revise hypothesis."` It fires for any
hardware rejection not matched earlier. A stub with cycles 1.10x, wall 1.11x,
CV 1%, host not quiet returns "Cycle regression (1.1000x): revert and revise
hypothesis." With the documented `--revert-on-reject` the edit is wiped too.

*Fix:* branch on `abba.verdict` and the sign of the ratio. Say "faster but the
host was loaded; re-run with `--wait-quiet-seconds`" for that case, and say
"regression" only when the ratio is below 1.

### G4. Multi-threaded workloads fail the quiet check on their own load — HIGH (Reviewer-read)

`quiet_for_timing` is `loadavg_1m < max(3.5, 0.55 × p_cores)`
(`profiler.py:88-93`), sampled at the start and end of each ABBA
(`:1366-1367`), so it includes the workload's own threads. A workload with T
busy threads drives the one-minute load average toward T over a minute of
controls and rounds. Separately, `min_pcore_share ≥ 0.90` rejects any workload
with more threads than P-cores. Controls call `run_abba_comparison` without
`wait_quiet_s`, so `--wait-quiet-seconds` does not help them.

*Fix:* measure host load excluding the benchmark (non-child CPU time delta, or
load sampled after a short idle before each phase), and scale the P-core floor
by `min(1, p_cores / threads)`.

### G5. macOS cycle counts exclude child processes — HIGH (Reviewer-run)

`proc_pid_rusage(pid)` covers only the exec'd process (`cpu_runner.c:98`,
`:863`); Linux uses `inherit=1`. On this host
`python3 -c 'sum(range(20000000))'` reported 726M cycles, and the same wrapped
in `sh -c '…; exit 0'` reported 12.8M. Any workload that is a shell or Python
driver, or forks workers, has its gate judged on the parent's few cycles. A
candidate that moves work into a child shows a large fake cycle reduction
with only the wall co-gate left.

*Fix:* detect it (`ri_child_user_time > 0`, or user+sys far below wall) and
fail with a specific verdict, or sum descendants.

### G6. Two-thirds of every iteration re-measures the unchanged incumbent — MEDIUM (Code-confirmed, Observed)

Default hardware `iterate`: three ABBA phases of (2 warmups + 5 × 4) = 66
timed samples, 44 of them A/A controls. The brief's own estimate for a 1.8 s
workload was 120 s per hypothesis. `--batch` multiplies all of it.

*Fix options:* derive A/A from the two baseline samples already in each ABBA
round; interleave a second baseline copy as a third arm; or cache the "before"
control per incumbent hash for a few minutes. Spend the saved runs on main
rounds.

### G7. Sensitivity floor is fixed and small wins are thrown away — MEDIUM (Reviewer-run)

`iterate` never passes `min_meaningful_speedup` (`autopilot.py:3402-3412`), so
the threshold is always 1.02. A true 2% gain at 0.5% noise was accepted
46/100; 3% was accepted 97–100/100; below 2% nothing lands. With
`--revert-on-reject`, a resolved 1.5% gain is reverted and lost, so several 1%
wins never compound.

*Fix:* a `--min-speedup` flag, a `PARKED_SMALL_GAIN` outcome that saves the
patch, and a way to re-measure parked patches together against the incumbent.

### G8. `turn2_brief` omits what the agent needs after a rejection — MEDIUM (Code-confirmed)

The hardware path prints point ratios only (`autopilot.py:1509-1564`,
`:1758-1784`). Missing:

- the interval and the A/A ratios (`REJECTED_UNCERTAINTY` says the interval
  did not support the gain but never prints it);
- distance to the bar or rounds needed ("1.03x ± 0.03; about 20 rounds would
  resolve it");
- a re-profile of the candidate: did the target's share move, where did the
  time go; Cachegrind deltas appear only on PMU-less Linux, so macOS gets no
  per-function feedback;
- a check that the hot function's machine code changed (a disassembly hash of
  the target symbol catches edits the compiler optimised away);
- the working-tree state when `--revert-on-reject` is not used.

### G9. Revert relies on an unvalidated patch — MEDIUM, data loss (Code-confirmed in part)

`_git_diff_vs_head` (`autopilot.py:1056-1072`) returns an empty patch when
`git diff` exits non-zero, times out at 15 s, or `git` is missing
(Code-confirmed). The reviewer reports that `_safe_revert_repo` does not check
the patch before `git checkout -- .`, so the only backup of the edit can be
empty, and a promote would write an empty `promoted.patch` (Reviewer-read).
`_exec_runner` uses `text=True`, which translates CRLF to LF, so patches for
CRLF sources no longer apply (Reviewer-run on the translation).

*Fix:* capture bytes; refuse to revert or promote unless the diff succeeded
and `git apply --check -R candidate.patch` passes.

### G10. False `NOOP_BUILD` when the agent already built its candidate — MEDIUM (Reviewer-read; rule Code-confirmed)

The rule at `autopilot.py:3232-3243` rejects when `cand_sha == pre_build_sha`
and the patch differs from the last iteration's patch. If an agent builds and
tests before calling `iterate` (natural from iteration 2 onward), both hold
and a real change is rejected as a stale build.

*Fix:* compare `cand_sha` with the previous iteration's candidate hash, not
the pre-build hash.

### G11. Smaller items (Reviewer-read)

- `ACCEPTED` without `--promote` leaves the incumbent unchanged, so the next
  candidate is credited with the earlier gain again (`autopilot.py:2966-2971`).
- Hardware held-out cases pass on point estimates ≥ 0.98 with no interval; the
  CPU-tier held-out needs the lower bound ≥ 0.98, which a neutral case rarely
  meets at 6 rounds on a VM.
- `EFFECTIVENESS_PLAN.md` P1.6 says `confirm` takes `--max-rounds`; the parser
  has no such flag. *Fixed: the plan now says so.*
- Sequential looks use the before-control resolution; the final gate uses the
  larger of before and after, so a run can stop on "gain" and then be rejected.
- macOS has no warm-cache guard (strace-only) and no CPU-time fallback tier
  (`task_clock_ns` is null), so when G1, G4 or G5 blocks the hardware gate
  nothing else is available.

---

## Findings: LLM loop and verification harnesses

### L1. The documented headless example can never succeed — HIGH (Code-confirmed)

`docs/LLM_HARNESS_GUIDE.md:78-80` runs `run_llm_optimize.py` with
`--project-root --test-cmd` only. Without `--build-cmd` there is no frozen
baseline (`autotuner.py:501`), `abba` stays `None` (`:657`), and
`accepts_optimization` is always false. The loop spends both turns and exits 2.

*Fix:* fail fast when no timing path is configured; correct the example.

### L2. The headless loop is cut off from the profiler — HIGH (Reviewer-read)

The turn-1 prompt is guardrails plus a synthetic dossier
(`autotuner.py:135-151`). `render_synthesis_dossier` already accepts
`sampled_profile` and `amdahl_entry`, but they are never passed. The user must
name `--function`. After a win the loop breaks (`run_llm_optimize.py:265`): no
re-profile, no second hotspot.

### L3. The prompt contract steers toward micro-tuning — HIGH (Reviewer-read)

The system prompt is "specializing in SIMD, cache hierarchy, branchless SWAR"
(`run_llm_optimize.py:198`), and the contract requires `XRAY_TILE`/`XRAY_STEP`
constants plus a tuning array (`autotuner.py:70-105`). Four of five corpus
fixes have no tile or unroll knob. Edits are one contiguous span of one
function in one file, so algorithmic, data-structure and caller changes cannot
be expressed.

*Fix:* make tuning constants optional; ask for ranked hypotheses first
(algorithmic, redundant work, layout, then SIMD); accept unified diffs applied
in the `ProjectCopy`.

### L4. No search strategy, thin turn-2 feedback — HIGH (Reviewer-read)

One sample per turn at `temperature=0`, two turns, stop on first accept. The
turn-2 prompt (`autotuner.py:695-702`) carries the verdict string but no
speedup ratio, no failing input or first differing offset, and compile errors
cut to the last 400 characters. There is no ledger of rejected hypotheses even
though `hypotheses.py` has one.

*Fix:* several candidates per turn from distinct hypothesis classes, a
no-progress budget instead of a turn count, a persisted hypothesis ledger in
the prompt, and feedback with ratios, intervals, the failing case and the head
of the compiler output.

### L5. No sanitizer or randomized pass — HIGH (Reviewer-run)

Harnesses compile at plain `-O3` (`diff_tester.py:348-349`, `c_harness.py:450`).
Inputs are seven fixed buffers of at most 521 bytes plus one 64 KiB periodic
buffer. A candidate that reads 64 bytes past the input and is wrong for
n > 100000 passed `diff-test` 7/7. Escaping by design: input over-read,
misalignment for `byte_transform`, overlapping buffers, lengths over 64 KiB,
data-dependent paths, and undefined behaviour that happens to work.

*Fix:* an ASan+UBSan build of both sides as a non-timed gate; inputs placed
flush against a `PROT_NONE` page; a seeded random pass varying size,
alignment, content class and fill.

### L6. Two acceptance standards — MEDIUM-HIGH (Reviewer-read)

`iterate`/`confirm` require A/A controls, an interval and held-out inputs.
`autotune --apply-winner` and the headless loop write source on bare
`accepts_optimization` with 2–3 rounds and no control (`autotuner.py:686-688`).

*Fix:* route apply through the controlled gate, or label the result screened
and refuse to apply.

### L7. C tuning overrides are silently ineffective — MEDIUM (Code-confirmed, Reviewer-run)

`apply_const_overrides` inserts `#undef K` / `#define K V` after the last
`#include` (`autotuner.py:266-279`), ahead of the candidate's own
`#define K 64`. The later definition wins, so every "variant" is the same code
under a different label unless the candidate wraps its define in `#ifndef`.
The receipt then reports a winning define set that was never in effect.

*Fix:* rewrite the existing `#define` in place as the Rust branch does, or
pass `-DK=V`, and verify that variants' object code differs.

### L8. Smaller items (Reviewer-read unless noted)

- Provider auto-detection picks the first set key among OpenAI, DeepInfra and
  OpenRouter (`run_llm_optimize.py:65-67`) while the default model is a
  DeepInfra-style ID, so project source can be posted to a vendor the user did
  not intend. Require an explicit provider.
- Reply parsing takes the longest fenced block (`autotuner.py:212`); a longer
  `bash` block rejects the whole reply, and invalid tuning JSON is swallowed
  with no feedback (Reviewer-run).
- Project mode gives each variant a cold full-project build with hard-coded
  180 s and 120 s timeouts, and runs commands without a shell, unlike
  `iterate`.
- Standalone timing uses one regime (64 KiB periodic data, 2,500 iterations,
  15 s timeout), so quadratic baselines time out and the largest algorithmic
  wins cannot be measured.

---

## Findings: corpus, skill and small bugs

### C1. The corpus tests the gate, not optimization ability — HIGH

Five C programs of about 30 lines each. It checks that `hunt` ranks the
function first, that `iterate` accepts a hand-written fix, and that A/A is not
accepted. It never checks whether the regime or prescription matches the
case's own `lesson`, which is why D1–D6 pass CI. Missing: Rust, C++ and Zig;
multi-file projects; SIMD, branch, allocation and layout cases; negative cases
where the obvious fix is slower or subtly wrong; wins in the 2–5% band; and an
LLM-in-the-loop score. `--aa-runs` defaults to 2, which the corpus README says
is too few to quote a false-accept rate.

### C2. `doctor` reports LLVM as missing when the tool is using it — LOW (Observed)

`doctor.py:72` uses a `PATH`-only lookup. `ir_asm_analyzer.py:39` also
searches `/opt/homebrew/opt/llvm/bin`. On this host `doctor` printed
`llvm_mca: missing` and advised installing LLVM while `hunt` compiled with
`/opt/homebrew/opt/llvm/bin/clang`. `doctor` should call the same finder.

### C3. Skill install path and invocation — MEDIUM (Reviewer-read)

`README.md:66`, `:92` and `docs/LLM_HARNESS_GUIDE.md:9-12` install to
`~/.agents/skills/` and claim Claude Code support; Claude Code reads
`~/.claude/skills/` or a project's `.claude/skills/` (not checked against a
live install). `SKILL.md` invokes `./scripts/cpu-xray`, which resolves only
when the working directory is the skill directory. The fast path never
mentions `rank-hypotheses` or experiment history. A differential edge-case
script skeleton for `confirm --test-cmd` would raise confirm quality.

### C4. Flaky live-timing assertion — LOW (Observed)

See "Test suite" above: `tests/test_autopilot.py:323`.

---

## What is solid

- **Fail-closed acceptance** and the separation of evidence tiers; a parity
  failure can never surface winner code.
- **The CPU-time tier's statistics:** Student-t intervals, Bonferroni looks on
  a fixed even schedule, drift charged to the candidate, steal scaling. The
  reviewer re-derived the t quantiles and the ABBA/BAAB pairing and found them
  correct.
- **Session handling:** flock, SHA and containment checks on baseline and
  incumbent, revert preflight (clean at hunt, HEAD unchanged, tracked-state
  snapshot, temp-index apply check), untracked files never deleted.
- **Source application:** atomic replace, content and inode re-check, mode
  preserved, candidates never written into the original tree during
  evaluation.
- **Discovery:** on the dogfood, `hunt` ranked the right function and
  extracted the right source in 8.5 s, with library time charged to callers.
- **Sampled-release analysis** (`sampled_mca`, `simd.py`, `simd_review.py`):
  carefully hedged and built on real sample weights. It is the best base for
  fixing D1 and D6.
- **Documentation accuracy:** about 150 documented flag/command pairs were
  checked against `--help` with none missing.
- **Honest wording** throughout: "hypothesis, not measured".

---

## Recommended order

1. **Make the corpus score advice (C1).** Assert regime and prescription
   against each case's `lesson`, then grow to about 30 cases across languages
   and bottleneck classes, with negative cases. Every item below then becomes
   measurable and stays fixed.
2. **Feed measurements into the classifier (D1, D5).** IPC, RSS, per-line
   sample share, libc share, stride. "Unknown" instead of 32 KiB.
3. **Replace the LZ4 text and add the missing families (D2, D3, D4).** Name
   the calls inside hot loops.
4. **Port the CPU-time tier's statistics to the hardware tier (G1, G2).** One
   change fixes both the lost 13x win and the false accepts.
5. **Fix the misleading diagnosis and enrich `turn2_brief` (G3, G8).**
   Re-profile the candidate; print the interval and distance to the bar.
6. **Close the measurement holes (G4, G5, G9, G10).** Self-load, child
   processes on macOS, patch validation before revert, the `NOOP_BUILD` rule.
7. **Cut the A/A cost (G6)** and add parked small gains (G7).
8. **Rebuild or retire the headless loop (L1–L4, L6).** Feed it a `hunt`
   session, allow multi-file diffs, try several hypotheses per turn, and route
   apply through the `iterate` gate.
9. **Add sanitizers and a seeded random pass (L5).**
10. **Small fixes:** `vcmeqq_u8` (D10), Apple CPU detection (D12),
    `#[cfg(test)]` truncation (D11), C `#define` overrides (L7), `doctor`
    tool lookup (C2), skill install path (C3), the flaky assertion (C4).

Items 2–5 are the ones that change what an agent does on its first and second
attempt. Item 1 is what keeps them from regressing.
