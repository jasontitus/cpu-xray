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
  clang, llvm and valgrind installed. *Planned.*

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
  interpretation ("slower, resolved", "inside A/A noise", ...).
- **P1.3 Evidence tiers for acceptance.** `iterate` and `confirm` take
  `--evidence {auto,hardware,cpu-time}` (default `auto`).
  - `hardware`: existing gate (`accepts_optimization` + paired uncertainty).
  - `cpu-time`: allowed only when the measurement has **no** hardware counters
    (a host with a PMU must use them). Requires fixed work, at least 5 rounds,
    both A/A controls run and *passed* on CPU time, a quiet host at start and
    end, a candidate paired interval with `lower ≥ max(1.02, 1 + A/A
    resolution)`, and `CPU_TIME_FASTER` after the control check.
  - `auto`: `hardware` when the measurement carried PMU counters, else `cpu-time`.
  The iteration verdict names the tier (`ACCEPTED` stays hardware-only;
  `ACCEPTED_CPU_TIME` for the weaker tier). Promotion records
  `incumbent_evidence_tier`; `confirm` reports the weakest tier along the
  promotion chain and reaches `SHIP_READY` only when every gate passes at a tier
  allowed by its own `--evidence`. PR dossiers state the tier.
  *Risks:* tier downgrade on a PMU host where counters vanish mid-run (handled:
  the existing mixed-evidence `CONTROL_FAILED` rule); shared-VM bias that A/A
  controls do not see (layout, P1.7); multiple-iteration selection bias
  (mitigated by mandatory `confirm` against the original baseline).
- **P1.4 Instruction-count fallback for discovery.** When live sampling yields
  no actionable hotspot on Linux and Valgrind exists, `hunt` ranks functions by
  Cachegrind instruction counts (`profile_mode: cachegrind_instructions`).
  Instruction share is not time share, so Amdahl fields are `null` and the
  brief says so. Hotspot rows are kept only when their source file exists
  (system libraries built without paths are excluded).
  *Risks:* memory-bound code ranks low by instruction share; AVX-512 binaries
  cannot run (reported).
- **P1.5 Instruction/branch deltas in iteration feedback.** When the
  measurement has no PMU and Valgrind exists, `iterate --simulate auto` runs
  Cachegrind on the candidate and on the compared binary (cached per binary
  SHA-256 in the session) and adds Ir/branch/mispredict/D1-miss ratios plus the
  top function deltas to the result and brief. `auto` skips workloads whose
  native run exceeds 2 s (Cachegrind is 20–100× slower); `always`/`never`
  override. Diagnostic only.
- **P1.6 Adaptive rounds.** `--max-rounds N` (>= `--rounds`) on `abba`,
  `iterate`, `confirm`. After `--rounds` complete rounds, interim looks happen on
  a fixed schedule (each look roughly 1.5× the previous round count, capped at
  `N`). The planned number of looks `K` is known in advance, and each look uses
  a Bonferroni-corrected two-sided level `1 − 0.05/K`, so the chance that any
  look stops on a wrong decisive answer is at most 5% under arbitrary
  dependence between looks. Stopping is allowed when the corrected interval is
  decisive (`lower ≥ t`, `upper ≤ 1/t`, or inside `[1/t, t]`); the final 95%
  interval and gates are then computed as today. The primary metric is cycles
  with a PMU, else task-clock. A/A controls run at `--rounds`.
  *Risks:* optional stopping bias (bounded by the correction), bootstrap
  instability at small n (min 5 rounds kept), runtime cap.
- **P1.7 Layout and environment noise controls.** `abba --layout-control`:
  the A/A control runs the baseline under different environment sizes
  (padding variable of 0–4 KiB) to expose stack-alignment sensitivity, and on
  Linux can disable ASLR through `personality(ADDR_NO_RANDOMIZE)` in the runner
  (`--no-aslr`). Building multiple link-order variants is project-specific and
  documented as a recipe rather than automated. *Planned.*
- **P1.8 Batching short workloads.** `--batch N` runs the command N times per
  sample and sums wall, CPU time and counters. `hunt` suggests `N` when one run
  is under 80 ms (target ≈300 ms per sample) and stores it in the session for
  `iterate`/`confirm`. Startup cost is measured, not hidden: it is part of each
  run. *Risks:* output files are cleaned between batch members; stdout parity
  still uses a single run.
- **P1.9 `cpu-xray doctor`.** Reports available tools (perf and its paranoid
  level, hardware PMU, Valgrind, clang, llvm-mca, llvm-symbolizer, xctrace),
  which evidence tier `iterate` can reach on this host, and what to install.

### P2. Measure more than CPU time

- **P2.1 Piped input.** `cpu_runner exec --stdin FILE`; `--stdin` on `hunt`,
  `abba`, `simulate`, recorded in the session. *Risks:* the file must be
  regular, opened without following symlinks, and hashed at `hunt` so a changed
  input is detected.
- **P2.2 Memory and allocations.** `cpu-xray memory -- cmd`: Valgrind DHAT
  summary (allocation count, bytes allocated, peak heap, top allocation sites)
  plus page faults from the runner. Peak RSS becomes a reported non-regression
  check in `iterate` (warning when the candidate's median peak RSS grows > 10%).
- **P2.3 System calls, I/O and threads.** Runner reports voluntary/involuntary
  context switches and page faults from `wait4`; `iterate` flags I/O-bound runs
  (CPU time / wall < 0.7 for single-threaded runs). `strace -c` summary when
  available. Thread-count sweeps are documented as `confirm --held-out` cases.
- **P2.4 Startup analysis.** Python `-X importtime` aggregation for Python CLIs
  (`cpu-xray startup -- python3 tool.py`), and dynamic-linker statistics
  (`LD_DEBUG=statistics`) for native tools. *Planned.*

### P3. Workload suites and libraries

- **P3.1 Workload suites.** `hunt --case "<args>"` (repeatable) records extra
  cases; `iterate` measures every case, requires parity on all, accepts on the
  geometric mean while rejecting any case below 0.98. *Planned.*
- **P3.2 Import existing benchmark results.** `cpu-xray import-bench` reads
  Criterion `estimates.json`, Google Benchmark JSON, pytest-benchmark JSON and
  `go test -bench` text into one table, and compares two runs. These are
  diagnostic comparisons (no A/A, unless the user runs repeated captures).
  *Planned.*
- **P3.3 Go support.** pprof import for discovery. *Not started.*

### P4. Measure the tool itself

- **P4.1 Known-speedup corpus.** `benchmarks/known_speedups/`: small,
  self-contained programs, each with a baseline and a known faster variant and
  the function that should be found. A runner checks that `hunt` finds the
  right function, that `iterate` accepts the fix and that A/A runs (variant vs
  itself) are not accepted. Results are reported as hit rate and false-accept
  rate per evidence tier. *Planned.*

### P5. Agent ergonomics

- **P5.1 Shorter skill.** `SKILL.md` becomes a short fast path (`doctor`,
  `hunt`, `iterate`, `confirm`) with the long material moved to
  `references/`. *Planned.*

## Review log

Adversarial reviews of designs and diffs are recorded here with dispositions.
