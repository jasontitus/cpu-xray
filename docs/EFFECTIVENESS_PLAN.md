# Effectiveness plan: measuring and optimizing CLI tools and libraries

Status as of 2026-12-11. Source: a review of the codebase plus a dogfood run of
`hunt` → `iterate` on a small C CLI in a 4-vCPU KVM guest with no hardware PMU,
no `perf`, and Valgrind installed.

## Problems the dogfood run exposed

1. **`hunt` found no hotspots without `perf`.** Valgrind was installed and
   `cpu-xray simulate` attributed 99.85% of instructions to the right line in
   1.4 s, but `hunt` never falls back to it.
2. **`iterate` can never accept in a PMU-less VM.** Every candidate ends as
   `REJECTED_HARDWARE_EVIDENCE_UNAVAILABLE`; one iteration cost 38 s (67 runs).
3. **The feedback hid a real result.** The candidate was slower: 95% paired
   CPU-time interval [0.964, 0.988], A/A resolution about ±1.6%. It was labelled
   `CPU_TIME_NOISY` because 1/1.02 = 0.980 lies inside the interval, and the
   brief printed `speedup=0.9695301416952903` without the interval.
4. **A flaky test** (`tests/test_c_preprocessing.py`) asserted `"22"` was absent
   from text that contains a random temporary directory name.

## Principles kept from the existing design

- Fail closed. A weaker kind of evidence never silently satisfies a stronger
  gate; the kind of evidence is recorded next to every verdict and carried into
  `history.json`, `confirm`, and PR dossiers.
- Instruction counts and simulated cache/branch figures remain diagnostic.
  Fewer instructions can be slower (the zstd branchless rewrite: −40% simulated
  mispredicts, +22% instructions, 8% slower), so instruction counts are never an
  acceptance basis on their own.
- Default behaviour on hosts with a hardware PMU does not change.

## Work items

Each item lists the design, the risks an adversarial reviewer should probe, and
status. Items are ordered by priority.

### P0. Housekeeping

- **P0.1 Flaky test.** Assert only on code text. *Done.*
- **P0.2 CI.** GitHub Actions workflow running the unit suite on Ubuntu with
  clang, llvm and valgrind installed. *Done.*

### P1. Useful results on ordinary hosts

- **P1.1 CPU-time verdict taxonomy.** With a paired interval:
  `lower ≥ t` → `CPU_TIME_FASTER`; `upper ≤ 1/t` → `CPU_TIME_REGRESSION`;
  interval inside `[1/t, t]` → `CPU_TIME_NEAR_PARITY`; otherwise, if
  `upper < 1` → **`CPU_TIME_SLOWER`** (statistically slower, magnitude below the
  threshold); if `lower > 1` → **`CPU_TIME_SMALL_GAIN`**; else `CPU_TIME_NOISY`.
  The two new verdicts never accept anything; they only stop misreporting a
  resolved small effect as noise.
  *Risk:* downstream code that string-matches verdicts. Audit all consumers.
- **P1.2 Readable briefs.** Turn-2 briefs show the CPU-time ratio, interval,
  A/A resolution and verdict, rounded to 4 significant digits, and a one-line
  interpretation ("slower, resolved", "inside A/A noise", ...). *Done.*
- **P1.3 Evidence tiers for acceptance.** `iterate` and `confirm` take
  `--evidence {hardware,cpu-time}` (default `hardware`; there is no `auto`,
  per design review 1).
  - `hardware`: existing gate (`accepts_optimization` + paired uncertainty),
    unchanged.
  - `cpu-time` (opt-in, weaker): allowed only when no hardware counters were
    seen in `hunt`, in any sample, or in either A/A control. Requires fixed
    work, at least 6 rounds, both A/A controls with a Student-t resolution
    ≤ 25%, hypervisor steal ≤ 2% in the run and both controls, a quiet host,
    a paired-round Student-t interval on CPU time with
    `lower ≥ max(threshold, 1 + A/A resolution)`, and a wall-time co-gate
    (`lower > 1`, point ratio ≥ 1.01) so that trading CPU for waiting cannot
    pass. With adaptive rounds the intervals use the corrected per-look level
    and the sequential decision must be `gain`.
  - The 25% A/A cap is a sanity check only. Drift between identical runs is
    already charged to the candidate by raising the required lower bound;
    using A/A "interval excludes 1.0" as a veto rejected a real 12× win in the
    dogfood (2.6% drift on a shared VM).
  The iteration verdict names the tier: `accepted`/`ACCEPTED` stay
  hardware-only; the weaker tier reports `ACCEPTED_CPU_TIME` (or
  `REJECTED_CPU_TIME_GATE` with reasons) plus `accepted_tier`. Promotion records
  `incumbent_evidence_tier`. `confirm --evidence cpu-time` requires CPU-time
  non-regression gates on the primary and held-out cases and reports
  `SHIP_READY_CPU_TIME` (`ship_ready` stays false). PR dossiers state the tier.
  CLI exit status is 0 for either tier's success.
  *Risks:* shared-VM bias that A/A controls do not see (layout, P1.7);
  multiple-iteration selection bias (mitigated by `confirm` against the
  original baseline). *Done.*
- **P1.4 Instruction-count fallback for discovery.** When live sampling yields
  no actionable hotspot on Linux and Valgrind exists, `hunt` ranks functions by
  Cachegrind instruction counts (`profile_mode: cachegrind_instructions`).
  Instruction share is not time share, so Amdahl fields are `null` and the
  brief says so. Hotspot rows are kept only when their source file exists
  (system libraries built without paths are excluded).
  *Risks:* memory-bound code ranks low by instruction share; AVX-512 binaries
  cannot run (reported). *Done* (rows are kept only inside the project roots).
  *Revised after the corpus (P4.1):* exclusive Cachegrind counts ranked `main`
  above `upcase` when 98.5% of instructions were in libc `strlen` called from
  `upcase`. The fallback now runs Callgrind and credits each project function
  with its own instructions plus the inclusive cost of calls it makes directly
  into non-project code; calls between project functions are not added, so
  project chains are not double counted (qsort-style callbacks are, and the
  warning says so). The hot line includes those library calls, so it points
  at the loop that calls `strlen`. GCC clone suffixes (`.constprop.0`) are
  stripped from names. `profile_mode` keeps its old value for compatibility.
- **P1.5 Instruction/branch deltas in iteration feedback.** When the
  measurement has no PMU and Valgrind exists, `iterate --simulate auto` runs
  Cachegrind on the candidate and on the compared binary (cached per binary
  SHA-256 in the session) and adds Ir/branch/mispredict/D1-miss ratios plus the
  top function deltas to the result and brief. `auto` skips workloads whose
  native run exceeds 2 s (Cachegrind is 20–100× slower); `always`/`never`
  override. Diagnostic only. *Done:* cached under `<session>/simulations/`, keyed by
  binary SHA-256, arguments, cwd, stdin hash, Valgrind version and options (only
  successful reports are cached); outputs are cleaned around each run and stdin is
  re-verified afterwards. The brief adds an "Instruction Counts" section.
- **P1.6 Adaptive rounds.** `--max-rounds N` (>= `--rounds`) on `abba` and
  `iterate` (`confirm` takes `--rounds` only). After `--rounds` complete rounds, interim looks happen on
  a fixed schedule (each look roughly 1.5× the previous round count, capped at
  `N`). The planned number of looks `K` is known in advance, and each look uses
  a Bonferroni-corrected two-sided level `1 − 0.05/K`, so the chance that any
  look stops on a wrong decisive answer is at most 5% under arbitrary
  dependence between looks. Stopping is allowed when the corrected interval is
  decisive (`lower ≥ t`, `upper ≤ 1/t`, or inside `[1/t, t]`); the final 95%
  interval and gates are then computed as today. The primary metric is cycles
  with a PMU, else task-clock. The before control starts at `--rounds` and
  grows to each look's round count before the comparison continues; the after
  control runs at the final count. (It first stayed at `--rounds`, which fixed
  the required gain at that small sample's uncertainty however long the
  comparison ran.) Growth depends only on the comparison continuing, never on
  what the control measured, so a control is not extended until it looks good.
  The cost: "no gain" is only called below the lowest bar the run could still
  reach, so a rejected idea on a noisy host uses up to about 3 × `N` rounds.
  *Risks:* optional stopping bias (bounded by the correction), bootstrap
  instability at small n (Student-t intervals replace the bootstrap for
  stopping decisions), runtime cap. *Done:* looks use even round counts; the
  decision combines the gate metric with the wall-time co-gate.
- **P1.7 Layout and environment noise controls.** `abba --layout-control`:
  the A/A control runs the baseline under different environment sizes
  (padding variable of 0–4 KiB) to expose stack-alignment sensitivity, and on
  Linux can disable ASLR through `personality(ADDR_NO_RANDOMIZE)` in the runner
  (`--no-aslr`). Building multiple link-order variants is project-specific and
  documented as a recipe rather than automated. *Deferred, with reasons:* on
  Linux, ASLR already re-randomizes stack, heap and mmap bases on every exec, so
  per-round environment padding mostly duplicates it; `--no-aslr` would pin one
  layout, trading bias for lower noise, which is the wrong trade for an
  acceptance gate. The dominant layout effect (function and loop alignment from
  link order) needs a rebuild, so it stays a recipe in
  `references/MANUAL_WORKFLOW.md` ("compare both link orders", `-falign-loops`),
  and the skill asks for that check on gains under 10%. Revisit if the corpus
  gains a case where layout alone flips a verdict.
- **P1.8 Batching short workloads.** `--batch N` runs the command N times per
  sample and sums wall, CPU time and counters. `hunt` suggests `N` when one run
  is under 80 ms (target ≈300 ms per sample) and stores it in the session for
  `iterate`/`confirm`. Startup cost is measured, not hidden: it is part of each
  run. *Risks:* output files are cleaned between batch members; stdout parity
  still uses a single run. *Done:* any failing member fails the sample;
  `confirm` re-derives the batch per held-out case.
- **P1.9 `cpu-xray doctor`.** Reports available tools (perf and its paranoid
  level, hardware PMU, Valgrind, clang, llvm-mca, llvm-symbolizer, xctrace),
  which evidence tier `iterate` can reach on this host, and what to install.
  *Done.*

### P2. Measure more than CPU time

- **P2.1 Stdin from a file.** `cpu_runner exec --stdin FILE`; `--stdin` on `hunt`,
  `abba`, `simulate`, recorded in the session. *Risks:* the file must be
  regular, opened without following symlinks, and hashed at `hunt` so a changed
  input is detected. *Done:* `hunt` freezes a read-only copy in the session,
  verified before and after each measurement (`INPUT_CHANGED`). Without stdin,
  commands now read an empty stdin instead of inheriting the caller's.
- **P2.2 Memory and allocations.** `cpu-xray memory -- cmd`: Valgrind DHAT
  summary (allocation count, bytes allocated, peak heap, top allocation sites)
  plus page faults from the runner. Peak RSS becomes a reported non-regression
  check in `iterate` (warning when the candidate's median peak RSS grows > 10%).
  RSS warning: *done* (`resource_checks` in the iteration row). *Done:* `cpu-xray memory -- cmd`
  ranks allocation sites (first frame outside the allocator) by block count and by
  peak live bytes, reports bytes still live at exit, and flags short-lived churn
  and allocations that are barely touched; page faults and peak RSS come from a
  native runner run.
- **P2.3 System calls, I/O and threads.** Runner reports voluntary/involuntary
  context switches and page faults from `wait4`; `iterate` flags I/O-bound runs
  (CPU time / wall < 0.7). Runner counters and the waiting flag: *done*.
  `cpu-xray syscalls -- cmd` (`strace -f -c -w`): *done*; counts and errors are exact,
  times are ptrace-inflated so only shares are reported; flags waiting-dominated
  runs, >= 10k read/write calls and >= 100 failed path probes. `strace -c` summary when
  available. Thread-count sweeps are documented as `confirm --held-out` cases.
- **P2.4 Startup analysis.** Python `-X importtime` aggregation for Python CLIs
  (`cpu-xray startup -- python3 tool.py`), and dynamic-linker statistics
  (`LD_DEBUG=statistics`) for native tools. *Done* as `cpu-xray startup -- cmd`:
  clean runs give the wall time; traced runs set `PYTHONPROFILEIMPORTTIME=1`
  (so console-script entry points and subprocesses report too) and
  `LD_DEBUG=statistics`. Reports top-level imports by cumulative time, packages
  by non-overlapping self time, the interpreter floor (`python -c pass`) and
  loader cycles; flags imports above 30% of the traced run.

### P3. Workload suites and libraries

- **P3.1 Workload suites.** `hunt --case "<args>"` (repeatable) records extra
  cases; `iterate` measures every case, requires parity on all, accepts on the
  geometric mean while rejecting any case below 0.98. *Planned.*
  *Revised design (cost-driven):* timing every case in every iteration multiplies
  the slowest step by the number of cases, and `confirm --held-out` already
  times other inputs before shipping. So: `hunt --case` freezes each case's exit
  code and stdout hash (cases must not write files beyond the session's cleaned
  outputs; checked by snapshotting the working directory); `iterate` checks
  parity on every case before timing, which is cheap and catches input-specific
  bugs at the iteration that introduces them; `confirm` times every recorded
  case as held-out by default. `--case-timing all` on `iterate` opts into the
  geometric-mean gate when the user can afford it.
  *Done* (revised design below, after design review 2): `hunt --case`,
  per-iteration case parity, timed recorded cases in `confirm`, session v3.
  `--case-timing all` deferred.
  *Open question for review:* whether parity-only cases give a false sense of
  generality; the brief must say they were checked, not timed.
  *Implementation design, revised after design review 2 (table in the review log):*
  - `hunt --case "<args>"` (repeatable; shlex-split; same executable and frozen
    stdin as the primary). Each case runs twice on the frozen baseline with
    all session outputs cleaned first; differing stdout between the two runs
    is an error unless `--tolerance` is set. Any exit code is recorded
    (signals and timeouts are errors); non-zero cases also record a stderr
    hash. Cases equal to the primary or to an earlier case (same argv) are
    dropped; an output path shared with the primary is an error.
  - `iterate` checks every case after the primary parity check and before
    timing: exit code, stdout (or `--tolerance`, which re-runs the frozen
    baseline for that case), stderr for non-zero exits, and output files.
    With `--allow-different-output` only the exit code is checked unless
    `--verify-cases` runs `--verify` per case (with `CPU_XRAY_CASE_INDEX`,
    `CPU_XRAY_CASE_ARGS` and that case's stdout). The brief says which
    checks ran and that cases are not timed.
  - `confirm` times up to `--recorded-cases N` (default 3) recorded cases
    that exit 0, reported separately from `--held-out` (they are visible to
    the agent, so they are not held-out evidence), with a cost estimate
    printed first. The "no held-out workloads" advisory stays unless the
    user passed `--held-out`.
  - Sessions become version 3; version 2 sessions load with no cases and
    the brief says the file-access check below is unavailable for them.
  - `--case-timing all` (geometric-mean gate in `iterate`) stays deferred.
- **Warm caches and timed-run divergence (open item from code review 1).**
  *Done* as revised: strace file-access comparison (`UNTRACKED_FILE_ACCESS`,
  `--allow-file-access`, `--no-file-access-check`) in `iterate` and
  `confirm`, and stdout hashing of timed candidate runs
  (`TIMED_OUTPUT_CHANGED`).
  A candidate that writes or reads a cache (memoizing results to disk) runs
  warm in every timed run. The first design (working-directory snapshots)
  missed caches that already exist, caches outside the working directory and
  candidates that behave differently only when timed. Revised design:
  - *File-access comparison (Linux with strace):* in `iterate`, and for the
    primary and each held-out command in `confirm`, run the baseline and the
    candidate once each under `strace -f` (open, creat, rename, unlink,
    mkdir, truncate; successful calls only). Paths are normalized (each
    side's executable directory becomes `<exe>`; `/proc`, `/dev`, `/sys` and
    `*.pyc` are ignored). A path the candidate opens, reads or writes that the
    baseline does not, or that the candidate writes where the baseline only
    reads, stops the iteration with `UNTRACKED_FILE_ACCESS` before timing,
    listing the paths. `--allow-file-access GLOB` (repeatable) accepts
    intended new files (a lookup table). Without strace the check is reported
    as unavailable.
  - *Timed stdout:* after every timed candidate sample, the stdout of its last
    run is hashed against the frozen baseline hash (when byte parity is
    required). A mismatch ends timing with `TIMED_OUTPUT_CHANGED`.
- **P3.2 Import existing benchmark results.** `cpu-xray import-bench` reads
  Criterion `estimates.json`, Google Benchmark JSON, pytest-benchmark JSON and
  `go test -bench` text into one table, and compares two runs. These are
  diagnostic comparisons (no A/A, unless the user runs repeated captures).
  *Done:* `cpu-xray import-bench PATH [--compare PATH2]`, also reading hyperfine
  JSON. Comparisons use unpaired Welch t-intervals on log times where both sides
  have samples, report `NO_INTERVAL` otherwise, and always print the caveat that
  separate captures cannot separate drift from change.
- **P3.3 Go support.** pprof import for discovery. *Done:* `cpu-xray pprof
  PROFILE` reads gzip or raw pprof protobuf (Go `-cpuprofile`, pprof-rs,
  `pprof -proto` output) with a built-in decoder and ranks functions by flat,
  cumulative and *attributed* share. The attributed column charges runtime,
  standard-library and dependency-module leaf time to the nearest project
  frame, as the Callgrind fallback does. Project code is the module named by the
  nearest `go.mod` (plus `main`), else files under `--project`. Checked on a
  real Go profile: the `strings.Index` loop's function gets 100% attributed
  with 0% flat. Timing still goes through `hunt`/`iterate` on the binary.

### P4. Measure the tool itself

- **P4.1 Known-speedup corpus.** `benchmarks/known_speedups/`: small,
  self-contained programs, each with a baseline and a known faster variant and
  the function that should be found. A runner checks that `hunt` finds the
  right function, that `iterate` accepts the fix and that A/A runs (variant vs
  itself) are not accepted. Results are reported as hit rate and false-accept
  rate per evidence tier. *Done:* four C cases (`strlen_loop`,
  `quadratic_distinct`, `column_major`, `invariant_call`), runner
  `run_corpus.py`, manual CI job. First result on this VM (no PMU, CPU-time
  tier, 6 rounds): before the Callgrind change, 3/4 hotspots (strlen_loop
  missed); after, 4/4 hotspots, 4/4 fixes accepted (3.0x-47x), 0/8 A/A
  accepts. Building the corpus also caught two broken case designs (GCC
  hoisting a pure function out of the loop; an init loop that really was the
  hotspot), which is why cases are now timed with both GCC and Clang.
  `small_redundant_pass` adds a ~8% win: accepted at 1.07x CPU time with 6
  rounds, 0/3 A/A accepts. A 20-run A/A on that case (real runs, this VM):
  0/20 accepted while the 1.08x fix was accepted, which bounds the real-host
  false-accept rate below ~14% (95%, one-sided). The stronger evidence is code
  review 1's Monte Carlo through the real gate (0/300 at 6 rounds, 0/200 with
  sequential looks).

### P5. Agent ergonomics

- **P5.1 Shorter skill.** `SKILL.md` becomes a short fast path (`doctor`,
  `hunt`, `iterate`, `confirm`) with the long material moved to
  `references/`. *Done:* SKILL.md is 49 lines (was 221); the full autopilot
  text is `references/AUTOPILOT.md` and the six-step workflow is
  `references/MANUAL_WORKFLOW.md`, both moved verbatim.

## Review log

Adversarial reviews of designs and diffs are recorded here with dispositions.

### Design review 1 (independent reviewer, before implementation of P1.3–P2.1)

| Finding | Severity | Disposition |
|---|---|---|
| SLOWER/SMALL_GAIN wording claims a magnitude the interval does not show | should-fix | Fixed: "resolved slower/faster; not shown to exceed the threshold". |
| Brief mixes median ratio with a paired-mean interval | nit | Fixed: CPU-time evidence reports `paired_ratio`; briefs show it. |
| CPU-time tier has no wall-time co-gate (sleeping/fewer threads/IPC lowers CPU time but is slower) | blocker | Adopted: tier also requires paired wall interval lower bound > 1 and wall speedup ≥ 1.01. |
| `auto` silently reuses `ACCEPTED`/`SHIP_READY`/exit 0 | blocker | Adopted: `accepted`, `ACCEPTED`, `SHIP_READY` stay hardware-only. The weaker tier is opt-in with `--evidence cpu-time` and reports `ACCEPTED_CPU_TIME` / `SHIP_READY_CPU_TIME` plus `accepted_tier`. No `auto`. |
| Percentile bootstrap under-covers at n=5 (≈0.63× a t-interval) | blocker | Adopted: the CPU-time tier uses a Student-t interval on per-round log ratios and needs ≥ 6 rounds. Existing bootstrap fields are kept for compatibility. |
| PMU presence decided per measurement; counters can vanish | should-fix | Adopted: tier is ineligible if any sample (including controls) has PMU counters, or if `hunt` saw counters; both A/A phases must be present and pass. |
| Held-out cases have no CPU-time gate | should-fix | Adopted: CPU-time tier requires held-out CPU-time interval lower bound ≥ `--min-held-out-ratio`. |
| Quiet host judged by loadavg only; steal invisible | should-fix | Adopted: ABBA records `/proc/stat` steal share over the run; tier fails above 2%. |
| `session_status` picks best by cycles (0 for CPU-time rows) | should-fix | Adopted: best = promoted incumbent. |
| Cachegrind fallback: "file exists" admits system headers and rejects relative paths | should-fix | Adopted: resolve relative paths against repo and cwd; require the file inside the repo (or cwd when no repo). |
| Cachegrind counts are exclusive; libc time disappears | should-fix | Fixed later (P1.4 revision): Callgrind, with library calls charged to the project caller. |
| ISA dispatch differs under Valgrind | should-fix | Adopted: warning in the brief. |
| Fallback has no time cap | should-fix | Adopted: skipped when one native run exceeds 4 s; timeout ≤ 600 s. |
| Simulation cache key too narrow | should-fix | Adopted: key = binary hash, argv, cwd, stdin hash, Valgrind version. |
| Adaptive rounds: final uncorrected look breaks the 5% claim; bootstrap bounded by sample extremes | blocker ×2 | Adopted: all looks, including the last, use t-intervals at the Bonferroni level `1 − 0.05/K`; adaptive acceptance uses those corrected intervals. |
| Stopping metric differs from the gate | should-fix | Adopted: stop only when every gate metric is decisive (all lower bounds above the threshold, or any upper bound below it). |
| Looks at odd round counts unbalance ABBA/BAAB | nit | Adopted: looks only at even round counts. |
| Timed runs send stdout to /dev/null while parity writes a file (grep behaves like -q) | should-fix (pre-existing) | Adopted: timed samples write stdout to a scratch regular file. |
| Batching: RSS must be max, residency cycle-weighted, any failing member fails, timeout scales; per-case N | should-fix | Adopted. |
| stdin input can be modified by a candidate; check-then-use | blocker | Adopted: `hunt` copies the input read-only into the session, hashes it, and every run uses that copy; iterate/confirm re-hash before measuring. |
| A regular file is not a pipe | should-fix | Adopted in wording: the item is "stdin from a file". Pipe mode deferred. |
| `SESSION_VERSION` not bumped → older tools ignore new fields | should-fix | Adopted: version bump; older sessions load with stdin=None, batch=1, tier=hardware. |
| Layout padding only in A/A is lopsided | should-fix | Adopted for P1.7: padding varies per round in both control and candidate ABBA, same value within a round. |
| ≥0.98 per-case gate on point estimates; false-accept rate needs many A/A trials | nit | Noted for P3.1/P4.1. |

### Code review 1 (independent reviewer, diff `9cb00ea..0d6bb16`)

The reviewer ran Monte Carlo trials through the real `run_abba_comparison` and
gate with stubbed measurements: A/A at 6 rounds 0/300 accepted, A/A with
sequential looks to 40 rounds 0/200, true 1.019x (below threshold) 1.7%,
CPU 1.10x with wall 0.97x 0/15, real 10% gain 15/15. No path to a false
`ACCEPTED_CPU_TIME`/`SHIP_READY_CPU_TIME` or exit 0 was found; hardware
`ACCEPTED`/`SHIP_READY` semantics are unchanged.

| Finding | Severity | Disposition |
|---|---|---|
| Sequential "gain" used a lower bar than the gate (no A/A resolution, no 1.01 wall point estimate), so a look could stop on a gain the gate then rejected | should-fix | Fixed: looks use `max(threshold, 1 + before-control resolution)` without a PMU and require wall point estimates (paired ratio and ratio of medians) ≥ 1.01. |
| Steal divided by all jiffies, so idle vCPUs dilute it (8% on 1 of 4 vCPUs reads 2%) | should-fix | Fixed: steal / busy jiffies (idle and iowait excluded). |
| PR dossier shows no CPU-time evidence for the CPU-time tier | should-fix | Fixed: dossier and confirm brief render each CPU-time gate (intervals, level, required bound, A/A drift, wall, reasons). |
| Briefs show the bootstrap interval and an A/A bootstrap verdict next to a Student-t gate result | should-fix | Fixed: the gate line comes first; the bootstrap line is labelled advisory; the history column shows the gated interval (marked `t`); `abba` warns that a post-stopping interval is not a 95% interval. |
| Look schedule can exceed `--max-rounds` (5,5 → 6) | nit | Fixed: never exceeds the cap. |
| A/A controls not held to 6 rounds | nit | Fixed: each control needs ≥ 6 rounds for the CPU-time tier. |
| Executable named `stdin.bin` collides with the frozen input | nit | Fixed: `hunt` refuses that name when `--stdin` is used. |
| Runner: stdin opened as fd 0 kept `FD_CLOEXEC`; `--stdin ""` ignored | nit | Fixed (also for stdout); empty path is reported as `invalid_stdin`. |
| Duration estimate ignores ~2 ms per runner launch | nit | Fixed: estimate adds it per batch member. |
| New untracked caches/outputs created by a candidate are not cleaned between timed runs (warm timed runs vs cold parity) | pre-existing | Open. Candidate: snapshot the working directory before/after the parity run and refuse or clean new files. |


### Code review 2 (independent reviewer, commits after `0d6bb16` through `38af8d5`)

The reviewer built C, C++ (g++ and clang++) and Rust programs and ran the
Callgrind ranking, `iterate --simulate`, `startup` and the corpus runner
against them.

| Finding | Severity | Disposition |
|---|---|---|
| Callgrind ranking took a function's file from `fl=`, the file of its first instruction, which for Rust and C++ is often an inlined header; the hot function was dropped from the ranking | blocker | Fixed: a function is project code if `fl` or any file it has own cost in is a project file; its row uses the project file with most of its cost. Rust `hot` now ranks first at 99.3%. |
| A callee without `cfl=`/`cfi=` was put in the caller's `fl` file, not the current inline file | should-fix | Fixed: the default is the current `fi`/`fe`, as in `callgrind_annotate`. g++ and clang++ `work` rank first. |
| Library code that calls back into the project (qsort comparators, iterator adaptors) charged the callback's cost to the wrapper as well | should-fix | Fixed: a library edge is discounted by the share of its inclusive cost that re-enters project code (self-recursive edges left out of both sides). A qsort example ranks the comparator at 94% and the wrapper at 6%. |
| clang writes `<comp_dir>//<absolute path>` and relative `../src/x.c` paths, which did not resolve to project files | should-fix | Fixed: both forms resolve (relative paths by unique suffix match under the project roots). Tested. |
| Recursion levels (`f'2`) and clones (`.constprop`, `.llvm.N`) produced separate rows | should-fix | Fixed: Callgrind runs with `--separate-recs=1`, and rows merge by bare name and file. |
| `simulate` decoded the workload's stdout as text and failed on binary output | should-fix | Fixed: the workload's stdout goes to /dev/null; stderr is decoded with replacement. |
| `startup --stdin` accepted pipes and FIFOs, which block or drain after the first run | should-fix | Fixed: stdin must be a regular file (not a symlink); other inputs get a clear error. |
| `startup` charged the interpreter's own startup imports to the program, and the floor ran without the program's interpreter flags | should-fix | Fixed: imports already loaded by `<interpreter> <flags> -c pass` are subtracted, and the floor uses the same flags (`-S`, `-E`, `-X ...`, env-shebang `-S`). |
| Corpus: when a fix was not promoted, the A/A runs compared slow against fast code; crashed A/A runs scored as clean | should-fix | Fixed: `slow.c` is restored and rebuilt before the A/A runs; A/A runs without a verdict, and fixes that error, count as errors and fail the summary. |
| "Mostly waiting" fired on short runs whose wall time is mostly fork/exec | should-fix | Fixed: also requires more than 5 ms off CPU per run. |
| Forked children were invisible to Callgrind and Cachegrind | should-fix | Fixed: `--trace-children=yes` with one output per process; counts are summed and a `MULTIPLE_PROCESSES` warning is shown. |
| Hot line inside inlined code points at the call site | nit | Partly fixed: inlined cost is charged to the last own-file line before it. For C++ template code the reported line can still be the call site, not the loop inside the template; documented in `AUTOPILOT.md`. |
| Simulation cache key ignored argument files | nit | Fixed: the key includes SHA-256 of argument files up to 64 MiB. |
| `.llvm.N` clone suffix not stripped; library-share warning used a fixed figure; SKILL.md implied Cachegrind deltas always appear | nit | Fixed: suffix stripped; the warning reports the actual attributed share; SKILL.md says deltas appear only without hardware counters and for runs ≤ 2 s. |

Corpus after the code review 2 fixes (no-PMU VM, `--evidence cpu-time`, 6
rounds, 2 A/A runs per case): hotspots 5/5, A/A false accepts 0/10, no
errors; fixes accepted 4/5. `invariant_call` (a 30x fix) was rejected
because hypervisor steal measured 2.11% against the hard 2% cap, and
accepted on a rerun. A 2% steal share cannot explain a 30x gain, so the hard
cap was replaced: up to 2% nothing changes; between 2% and 10% the required
CPU-time bound (and the held-out non-regression floor) is multiplied by
1 + 2 × (steal − 2%), the worst-case inflation of the baseline arm if all
steal landed there; above 10% the host is rejected.

### Design review 2 (independent reviewer, P3.1 cases and untracked writes, before implementation)

| Finding | Severity | Disposition |
|---|---|---|
| A cache that already exists (from the agent's manual testing) is only read during parity, so a snapshot sees nothing; caches in `/tmp` or `~/.cache` are missed | blocker | Accepted: replaced snapshots with a strace file-access comparison of one baseline and one candidate run, which covers any location and caches that already exist. |
| The candidate can detect timed runs (its stdout path differs) and behave differently; timed output is never checked | blocker | Accepted: stdout of each timed candidate sample is hashed against the frozen hash. |
| `volatile_paths` from one hunt run: false positives (timestamped names, editors) and false negatives (cache in a volatile path) | should-fix | Resolved by the redesign: the comparison is per iteration against a baseline run, not against a hunt-time record. |
| Directory mtimes, `--verify` scratch files inside the snapshot window | should-fix | Resolved by the redesign (no snapshots; only the workload is traced). |
| 50k-entry cap silently disables the check | should-fix | Resolved by the redesign (no tree walk). |
| `--allow-untracked-writes` still allowed acceptance with a warm cache | should-fix | Replaced by `--allow-file-access GLOB`, which accepts named paths only. |
| `confirm` not covered | should-fix | Accepted: primary and held-out commands are checked in `confirm`. |
| Case outputs vs the no-writes rule | should-fix | Resolved: cases are parity-checked only; the file-access check applies to timed commands. |
| Cases forced to exit 0; stderr ignored | should-fix | Accepted: any exit code recorded, stderr hashed for non-zero exits, those cases are never timed. |
| Run-to-run varying case output | should-fix | Accepted: each case runs twice at hunt. |
| `--allow-different-output` reduces cases to exit codes | should-fix | Accepted: `--verify-cases` opt-in, and the brief states exit-code-only. |
| Recorded cases are not held-out evidence | should-fix | Accepted: reported separately; held-out advisory kept. |
| `confirm` cost and multiple per-case gates | should-fix | Partly: capped at `--recorded-cases N` (default 3) with a cost estimate; the per-case non-regression rule is unchanged (a pooled rule is future work). |
| Session version | should-fix | Accepted: version 3. |
| `.git` / `__pycache__` hiding places | nit | Resolved: only `*.pyc` is ignored in the file-access comparison. |
| mtime spoofing | nit | Resolved by the redesign. |
| Case isolation, output collisions | nit | Accepted: outputs cleaned before each case; collisions rejected. |
| Per-case stdin, dedup, stored baseline stdout | nit | Dedup on argv accepted; per-case stdin deferred. |

### Code review 3 (independent reviewer, diff `08e7052..4f41dfe`: cases, warm-cache guard, timed stdout, steal factor)

| Finding | Severity | Disposition |
|---|---|---|
| Paths under the candidate's executable directory were renamed `<exe>/…` while the baseline's stayed raw, so any workload reading an input next to a binary built in its working directory was rejected | blocker | Fixed: raw paths match first; only unmatched paths are mapped to the other side's executable directory. Regression test added. |
| A cache readable without `open` (`readlink`, `stat`, xattrs) passed the guard: a symlink memo gave a 34x "speedup" | should-fix | Fixed: the trace covers `%file` (stat, readlink, access, xattr, utime, chdir, …). Reproduction now reports `UNTRACKED_FILE_ACCESS`. |
| All of `/dev/` was ignored, so `/dev/shm` memos passed | should-fix | Fixed: only character devices and `/dev/fd`, `/dev/pts` are ignored; `/dev/shm` and `/dev/mqueue` are checked. |
| False rejects: new system libraries, mkstemp/JVM temp files, `tmpfile()` paths | should-fix | Fixed: candidate-only reads of files unchanged since the session began are not caches; files created and removed within the run, `O_TMPFILE` and `(deleted)` paths are ignored. Python sources (`*.py`) read only by the candidate are ignored too. |
| Case output files not compared under `--tolerance`, and the baseline re-run deleted them | should-fix | Fixed: compared exactly in both modes, before the re-run. Test added. |
| `confirm` parity-checked only the timed cases | should-fix | Fixed: every case is parity-checked in `confirm`; a failure blocks `SHIP_READY`. Test added. |
| Sequential looks ignored the steal factor | should-fix | Fixed: each look reads steal so far and scales its bar. Test added. |
| Guard failed open without strace | should-fix | Fixed for `confirm`: `SHIP_READY` needs the check or an explicit `--no-file-access-check` waiver (recorded). `iterate` (screening) only reports it. |
| Steal factor leeway and the non-regression floor | nit | Documented the vCPU-concentration caveat; the held-out floor is scaled but capped at 1.0 so neutral cases stay passable. |
| Output files not hashed in timed runs; only the last batch member's stdout | nit | Open (low risk: parity and the file-access trace run first). |
| `-y` fd paths left escaped | nit | Fixed (`_unescape` handles octal and hex escapes). Test added. |
| `chdir`, symlink target text, traced stdout to /dev/null | nit | Fixed: per-process cwd tracking, symlink target skipped, traced stdout goes to a regular file. |
| Case `created_outputs` included heuristic paths that were never created | nit | Fixed: only paths the baseline created are recorded. `--case --flag` needs `--case=--flag` (argparse), documented here. |

Corpus after the Code review 3 fixes (file-access guard on, steal-scaled bar;
no-PMU VM, `--evidence cpu-time`, 6 rounds): hotspots 5/5, fixes accepted 5/5
(1.07x to 43.7x), A/A false accepts 0/10, no errors and no
`UNTRACKED_FILE_ACCESS` false rejections.

## Field trial: common slow CLI commands

Run on the same no-PMU cloud VM (Intel Xeon, AVX-512, no `perf`), using real
upstream code rather than the corpus. Each source change was written by hand
from what the tool reported, then judged by the tool.

| Command | Tool path | What the tool pointed at | Change tried | Verdict |
|---|---|---|---|---|
| `bzip2 -9 -c` on 8 MB of text (0.59 s) | `hunt`, `iterate --evidence cpu-time` | `mainSort` 46% (hot line in inlined `mainQSort3`), `mainGtU` 16% | compare the first 12 bytes in `mainGtU` as two big-endian words | `ACCEPTED_CPU_TIME`: 1.115x [1.071, 1.16], byte-exact, file access clean; instructions 0.916x, mispredicts 0.822x |
| `jq` group-by over a 27 MB JSON file (1.6 s) | `hunt`, `iterate` | flat profile: parser 16%, `jv_free` 9%, allocator 15% | copy runs of plain string bytes in `jv_parser_next` with one `memcpy` | `REJECTED_CPU_TIME_GATE`: 0.993x [0.957, 1.029]; instructions only 0.984x. A correct rejection: the strings are short. |
| `pip --version` (pip 26.2, 176 ms) | `startup`, then `abba --control` | 74% of the run is imports; the new chain table showed `rich.traceback` → `pygments.lexers` loaded only for `--debug` | defer two `rich.traceback` imports (vendored `rich/logging.py`, `cli/base_command.py`) | `CPU_TIME_FASTER`: 1.107x [1.088, 1.127] over 30 rounds (15 rounds were unresolved at ±5.9% A/A) |
| `pytest/black/mypy --version` | `startup` | 66-73% of each run is imports (pytest: `importlib.metadata`, `dataclasses`, `argparse`) | not tried | — |
| GNU `sort`, `grep`, `git status` (system binaries) | `syscalls`, `simulate` | `sort`: 69% of syscall time is `futex` waits, 1,954 4 KiB writes; 72% of instructions in stripped code (`???`) and 18% in `memcmp` | none: no symbols, no source | Only coarse guidance without debug symbols |

Tool gaps found and fixed in this round:

| Gap | Fix |
|---|---|
| `startup` ranked packages but did not say who imported them, so the fix (which import to defer) had to be found by hand | `startup` now lists the heaviest imports that cross a package boundary, with the importer chain. Vendored packages (`pip._vendor.rich`) count as their own package. After a fix, a re-run names the next importer (here `base_command` after `rich/logging`). |
| The hunt brief named the profiled function (`mainSort`) but showed the source of a different one (`mainQSort3`, inlined into it) without explanation | The brief adds a note naming the inlined function that holds the hot line. Qualified Rust/C++ names are matched by token, so they do not trigger it. |
| Guardrails said "target `AVX2` (512-bit SIMD)" on AVX-512 profiles (and SSE4.2 for 256-bit Kaby Lake) | `simd_target` picks an extension that has the profile's width. |

Open: `simulate` and `discover` give no hint when most cost sits in stripped
code (`???`); a note pointing at debug symbols (`debuginfod`, `-dbgsym`
packages) would help. Startup gains of about 5% need about 30 `abba` rounds on
this VM.

### Field trial 2: GNU sort with perf

The host now has perf 6.8 (software `cpu-clock` sampling; the VM exposes no
hardware counters), Ubuntu debug symbols for libc/coreutils/grep, and `bear`.
Workload: coreutils 9.4 `sort` (Ubuntu source, `-O2 -g`) on a 158 MB, 1.5M-line
synthetic access log.

| Step | Result |
|---|---|
| `hunt` before fixes | Top target `compare` at 9.2%; 79% of samples hidden as libc/kernel; "source file not found"; no extracted source |
| `hunt` after fixes | `compare` 62% (65% with `--parallel=1`), listing `__memcmp_evex_movbe` 54.6% as the library code it calls; source extracted from `compile_commands.json` |
| `iterate`, default (4 threads) | Inline 8-byte big-endian word compare before `memcmp`: CPU time 1.085x [1.05, 1.121] against a required 1.106 (A/A drift ±11%), wall 1.02x: `REJECTED_CPU_TIME_GATE`. Cachegrind: memcmp's D1 misses moved into `compare` (cache misses on line text, not call overhead, dominate). |
| `iterate`, `--parallel=1` | Same change: `ACCEPTED_CPU_TIME`, CPU 1.117x [1.092, 1.142] (A/A ±6.3%), wall 1.089x, byte-exact, instructions 0.86x. A re-hunt shows `memcmp` down from 54.6% to 12.6% of samples. |

Tool gaps found and fixed:

| Gap | Fix |
|---|---|
| perf-based `hunt` ranked raw leaf frames: time in `memcmp`, `read` and page faults was hidden as system time, so the function calling them looked minor | `hunt` charges libc/loader/kernel leaf time (and PLT stubs) to the innermost project frame and lists the library function per row (`LIBRARY_TIME_ATTRIBUTED`), as the Callgrind fallback already did. `discover` keeps raw frames. |
| Source lookup gave up when a basename matched twice (quilt's `.pc/` backup of `sort.c`) | Hidden directories are skipped; remaining ties are broken by the source path in the binary's DWARF. |
| The brief did not say what share of the target was library code it calls | "Includes library code it calls or inlines" line under the primary target. |
| Autotools projects have no compile database, so extraction failed on `config.h` with no guidance | The brief suggests `bear -- make` / `CMAKE_EXPORT_COMPILE_COMMANDS`. With a database the chunk extracts. |
| A GCC compile database made IR/MCA analysis fail ("IR target unknown") | IR is emitted with clang using the same flags, recorded as `compiler_substituted_for`. When GCC-configured headers do not compile with clang (gnulib does not), the error says to reconfigure with `CC=clang`. |

Corpus with perf sampling (all five hunts `perf:cpu-clock`, library
attribution on): hotspots 5/5, fixes accepted 5/5 (1.08x to 42.4x), A/A false
accepts 0/10.

Open: multi-threaded workloads have about twice the A/A drift on this VM, so
gains under about 10% need single-threaded runs or more rounds to resolve.

### Field trial 3: jq and GNU grep with perf

Same host and tools; each program was rebuilt from source with `-O2 -g` and a
`compile_commands.json` recorded by `bear`.

| Program and workload | perf hunt | Change | Verdict |
|---|---|---|---|
| jq 1.7.1 `group_by` over a 27 MB, 180k-row JSON file (1.6 s) | Memory management, not parsing: `jvp_array_free` 18.5% (16.7% in `free`), refcount increments 14.9%, `jv_mem_alloc` 11.7%. Under the hood, `malloc_consolidate` was about 15%: every free of a large array made glibc merge all fastbins. (The Cachegrind hunt had ranked the parser first by instruction count.) | `mallopt(M_MXFAST, 0)` at startup, glibc only. `GLIBC_TUNABLES=glibc.malloc.mxfast=0` first confirmed the cause: 1.61 s to 1.40 s. | `ACCEPTED_CPU_TIME`: CPU 1.114x [1.06, 1.172], wall 1.112x; instructions 1.004x, simulated D1 read misses 0.80x; peak RSS unchanged (323 MB vs 322 MB) |
| grep 3.11 `-cE '(GET\|POST) /api/v[12]/[a-z]+/[0-9]{4,5} HTTP'` on the 158 MB log in `C.UTF-8` (1.0 s; 0.17 s in the C locale) | `EGexecute` 80%, of which glibc `re_search` 77.8%: the DFA gives up on `[a-z]` in any multibyte locale, so every candidate line goes to the regex matcher | When the locale is UTF-8 and collates by code point (`C.UTF-8`, confirmed with `strcoll`), a bracket range with ASCII endpoints stays in the DFA, except under `-i` (case folding can match the Kelvin sign and long s). 495 adversarial comparisons (3 locales, 15 patterns, 10 option sets, invalid UTF-8) matched the original. | `ACCEPTED_CPU_TIME`: **5.8x** [5.61, 6.00], wall 5.75x; instructions 0.068x |

Tool gaps found and fixed:

| Gap | Fix |
|---|---|
| Profiling runs (perf, Cachegrind/Callgrind, the macOS sampler, the Python profiler, `startup`, `syscalls`) and the whole-process counter run sent the program's stdout to `/dev/null`. GNU grep then stops at the first match, so a grep hunt profiled 2 ms of work instead of 150 ms. (Timed ABBA runs already used a scratch file.) | `stdout_sink()`: stdout goes to an anonymous regular temp file. `exec_with_counters` defaults to a scratch file. A test checks that measured programs never see `/dev/null` as stdout. |
| Sessions did not record the locale. The grep result exists only in `C.UTF-8`; an `iterate` in another locale would compare different work. | `hunt` records `LANG`, `LANGUAGE` and `LC_*`; `iterate` and `confirm` refuse to run under a different locale and print the `export`/`unset` that restores it. Older sessions are not checked. |
| A compile database that did not cover the target file (an incremental `bear -- make` overwrites it) failed with "missing or ambiguous compile context" | The error names the file with no entry and says to touch the sources and record again. |

Benchmarking note: hyperfine's `--output=null` also hands grep `/dev/null`,
so grep timings taken that way measure the first-match shortcut.

Corpus after these fixes (perf sampling, scratch stdout): hotspots 5/5, fixes
accepted 5/5 (1.06x to 42.2x), A/A false accepts 0/10.

### Field trial 4: zstd with perf

zstd 1.5.5 (Ubuntu source, `-O3 -g`, compile database from `bear`).

| Workload | perf hunt | Change | Verdict |
|---|---|---|---|
| `zstd -q -c` (level 3) on the 158 MB log (0.84 s) | doubleFast match finder 37–40%, `ZSTD_count` 15.4%; forensics: serial dependency latency | 16-byte SSE2 loop in `ZSTD_count` | `REJECTED_CPU_TIME_GATE`: 1.031x [1.005, 1.057], required 1.034 (instructions 0.999x) |
| `zstd -q -19 -c` on an 8 MB text corpus (3.1 s) | `ZSTD_insertBtAndGetAllMatches` 47.3%, `MEM_readST` 21.1% (binary-tree walk, cache misses) | Prefetch both children's tree nodes and window bytes while the current match is counted | `ACCEPTED_CPU_TIME`: 1.119x [1.055, 1.186]; output byte-identical at levels 3, 16, 17, 19, `--ultra -22`, `--long` |

Tool gaps found and fixed:

| Gap | Fix |
|---|---|
| A GCC compile database was preprocessed with GCC and the result compiled with clang; GCC's `xmmintrin.h` does not compile under clang, so the brief had no IR forensics | When clang is substituted, it preprocesses too. |
| The brief listed library helpers at 0.1% (a timer interrupt, a stray PLT hit) | Helpers under 0.5% are hidden. |
| `iterate` and `confirm` defaulted to 5 rounds while CPU-time evidence needs 6, so `confirm --evidence cpu-time` could never pass on defaults | Default is 6 under `--evidence cpu-time` (5 otherwise); an explicit count below 6 is refused with the reason. |
| The confirm header counted only hardware held-out passes (`held-out=0/3` when all three passed their CPU-time gates) | CPU-time passes are counted, as the ship decision already did. |

## Adversarial review of the field-trial results

The four accepted C changes (grep 5.8x, jq 1.114x, sort 1.117x, zstd 1.119x)
were re-examined: an independent reviewer read the statistics and the patches,
and every claim was re-timed with a separate harness (not cpu-xray code: ABBA
order, CPU from `wait4` rusage, stdout to a file, binaries copied to paths of
equal length) and on held-out inputs chosen to make each change lose.

Harness noise floor first: the same binary against itself, a byte-identical
copy, and a clean rebuild with identical `.text` gave 0.986x, 1.003x, 1.004x
and (an earlier run) 1.031x. Differences under about 3% are noise on this VM,
and the harness's bootstrap interval is too narrow (the same-file run excluded
1.0). cpu-xray's gate uses a Student-t interval scaled by A/A drift instead.

| Claim | Re-timed on the trial workload | Held-out and controls | Verdict |
|---|---|---|---|
| zstd -19 prefetch 1.119x | 1.115x; with slots swapped 0.898x (= 1.114x) | Placebo (same prefetch count, already-cached addresses) 1.039x and 1.028x, inside noise; real tarballs of `/usr/include` 1.09x and `/usr/bin` 1.07x; `--ultra -22` 1.06x; 300 KB cache-resident input 1.04x (noise); level 3 (code untouched) 1.04x, CI includes 1. `confirm` held-outs 1.11x, 1.157x, 1.099x passed; its primary gate failed (1.11x [1.053, 1.17] against 1.082) because other work raised A/A drift to ±7.6% during the run. | Real, about 7–11% on text and 4–9% on binaries/headers, at levels 16+ only. The mechanism holds: the gain disappears when the data fits in cache and a placebo shows none. |
| grep 5.8x | 5.82x with `LC_ALL=C.UTF-8`, 5.81x with `LANG=C.UTF-8` | `LC_CTYPE=C.UTF-8` alone (this container's default) 0.99x: the patch checks that LC_COLLATE is C.UTF-8, and it is `C` there. `LC_ALL=C` 1.01x. Patched grep in C.UTF-8 against unpatched grep in C: 0.99x. | Real but narrow: C.UTF-8 now runs as fast as the C locale; `LC_ALL=C` already gave that. No change for en_US.UTF-8 (not installed here, so not tested). The earlier "3 locales" correctness sweep reached the new branch in only one (C.utf8). |
| sort 1.117x | 1.10x (`--parallel=1`); default parallelism 1.076x CPU, 1.015x wall | Lines sharing a 9-byte timestamp prefix **0.939x**; file paths (shared `/usr/…`) 0.962x; `LC_ALL=C.UTF-8` 0.98x (hard locale; the patched code is not reached). `confirm` with these held-outs: `NEEDS_WORK`, both held-outs failed (0.933x, 0.952x). | **Not a general improvement.** The 8-byte shortcut pays when lines differ early (the IP-prefixed log) and costs about 5% when they do not. The bswap compare is also wrong on big-endian hosts. |
| jq 1.114x | 1.122x; `GLIBC_TUNABLES=glibc.malloc.mxfast=0` on the *unpatched* binary 1.123x (no layout effect) | `jq .` 0.975x, `.[]` 0.971x, `.name` over 200k small objects 0.979x, `reduce range(3e6)` **0.938x**, startup 1.00x. `confirm` with two of these: `NEEDS_WORK`, held-outs 0.927x and 0.955x. | **Not a general improvement.** A trade-off that wins on large `group_by` and loses 2–6% elsewhere. |

What this says about the tool:

- The gate did what it claims: every accepted speedup reproduced within a few
  percent under a separate harness, and none was an artifact of build flags
  (identical producer strings; a clean rebuild had identical `.text`).
- `confirm` with adversarial held-outs caught both regressions. The failure
  was procedural: sort and jq were accepted by `iterate` on one workload and
  never confirmed. `iterate` now ends every accept with advice to run
  `confirm` with held-outs that take the slow path, and `confirm` without
  held-outs says the same.
- Same-binary A/A controls cannot see code-layout effects. Here a placebo
  build and a clean rebuild both stayed within the 3% noise floor, but a
  layout control (placebo build or one binary with a runtime switch) is the
  check to add when a claimed gain is near that floor.
