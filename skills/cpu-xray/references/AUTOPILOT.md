# Autopilot reference (`hunt` -> `iterate` -> `confirm`)

Full detail for the fast path summarized in [SKILL.md](../SKILL.md).


When the user gives you a single CLI workload command (for example `zstd -19 x.txt -o x.txt.zstd`, `./target/release/tool bench data.bin`, or `./parse twitter.json`) and wants you to find the slowest code and iterate on it automatically, use the high-level autopilot workflow:

0. **Check the host (`doctor`):** `./scripts/cpu-xray doctor` reports whether hardware counters, `perf`, Valgrind and the LLVM tools are usable, and which evidence tier `iterate` can reach here. On VMs without a PMU, hotspots come from Callgrind instruction counts (instruction share, not time share). Library calls, including callbacks back into the project, are charged to the calling project function. The hot line is the last line of that function's own file that Callgrind saw before the cost: for code inlined from headers or templates (C++ `std::`, Rust iterator chains) it can point at the call site rather than the expensive loop inside the inlined body and acceptance needs `--evidence cpu-time` (below).

1. **Intake & Profile (`hunt`):**
   ```bash
   ./scripts/cpu-xray hunt -- ./zstd -19 x.txt -o x.txt.zstd
   # Optional overrides: --output /tmp/zstd-hunt --repo ../zstd --build 'CFLAGS="-O3 -g" make -C programs -j zstd' --verify 'zstd -dc x.txt.zstd | cmp - x.txt' --instructions
   ```
   - **CLI syntax check:** Note that `zstd` needs `-o x.txt.zstd` (without `-o`, `zstd x.txt x.txt.zstd` treats both arguments as inputs). Remove any pre-existing output file before `hunt` (or pass `--output-file`), and never use input-deleting flags (`gzip` without `-k`, `zstd --rm`): `hunt` refuses destructive/in-place workloads so user inputs are never lost.
   - **Isolation & Intake:** Default sessions are created in `/tmp/cpu-xray-hunts/<exe>-<timestamp>` (never dirtying the git repo). `hunt` rejects binaries dynamically linked against in-repo `.dylib`/`.so` libraries (build statically, e.g., `make -C programs zstd-nomt` or `-DBUILD_SHARED_LIBS=OFF`), freezes the baseline binary (+ `.dSYM`), runs baseline dry-run on the frozen binary to capture PMU counters + exit/stdout/created-file SHA-256 oracles, auto-cleans created outputs before/after trials, profiles live hotspots (filtering system/unsymbolized frames), auto-detects the enclosing git repo & build command, extracts the #1 Amdahl hotspot + guardrails/forensics, and prints `<session>/turn1_brief.md`.
   - **Stripped system binary (`Repo: UNAVAILABLE`):** If the user named an installed system binary (e.g. `/opt/homebrew/bin/zstd`), locate or clone its source repo, build statically with `-O3 -g` (or Rust `debug = 2`), and re-run `hunt` on that local binary.
   - **More inputs (`--case`):** `hunt --case "<args>"` (repeatable) records extra argument strings for the same executable, including error paths (`--case ""` for a usage error). Each runs twice on the baseline (non-deterministic output is refused). `iterate` checks every case for parity before timing (exit code, stdout, output files, and stderr for non-zero exits; exit code only with `--allow-different-output` unless `--verify-cases`), but does not time them. `confirm` times up to `--recorded-cases N` (default 3) that exit 0, reported apart from `--held-out` because they were visible during tuning.
   - **Workload sizing:** Aim for `0.3–2.0 s` per single run (`SHORT_WORKLOAD` < 80 ms has high startup/sampling noise; `LONG_WORKLOAD` > 3 s makes 79-trial controlled ABBA slow).

2. **Edit & Verify Loop (`iterate`):**
   Read `turn1_brief.md` (and on later rounds, `iterations/iter_NNNN/turn2_brief.md`). Form **one** falsifiable hypothesis grounded in the hotspot and hardware counters (see [5-Regime Playbook](REGIME_PLAYBOOK.md)), edit the hot source file, then run:
   ```bash
   ./scripts/cpu-xray iterate <session_dir> \
     --hypothesis "<one-line falsifiable hypothesis>" \
     --rounds 6 --revert-on-reject --promote
   ```
   - Rebuilds via `/bin/sh -c` in the repo, rejects silent/stale no-op rebuilds, verifies exit + stdout + output-file SHA-256 parity (+ optional `--verify`, which receives `CPU_XRAY_CANDIDATE_STDOUT`) BEFORE timing, runs **A/A-controlled** palindromic hardware ABBA against the **current promoted incumbent** (so regressions over an earlier win can never be promoted!), requires `accepts_optimization` with paired Student-t lower bounds above the A/A drift floor and the additional bootstrap check `uncertainty_supports_gain` (pass `--no-control` only for fast unverified screening; screening cannot `--promote`), logs durable `history.json` + `turn2_brief.md`, and exits `0` only on confirmed hardware acceptance.
   - **Float parity:** byte-exact stdout is the default. When a legitimate reduction-order change moves printed distances by a ULP, pass `--tolerance '{"stdout":{"rtol":1e-5,"max_ulp":1}}'`. Only decimal/exponent literals are tolerant; integers (rowids/counts) and all other bytes stay exact, and the row records `correctness_mode=typed_tolerance` plus the observed error. Never combine it with `--allow-different-output`.
   - **Build-recipe parity:** `--promote` is refused when the effective `--build` command differs from the recipe that produced the compared binary; acknowledge intentionally with `--allow-build-change` (recorded as a confound in history and briefs).
   - **Warm-cache guard:** on Linux with strace, `iterate` and `confirm` run the baseline and candidate once each under strace and stop with `UNTRACKED_FILE_ACCESS` when the candidate opens, creates or deletes a path the baseline does not touch (or writes one the baseline only reads): a disk cache, even one left by your own manual test run, would make every timed run warm. Pass `--allow-file-access GLOB` for an intended new file (a lookup table). Reads of files unchanged since `hunt` (a newly linked system library), Python sources, character devices and temporary files the run removes are not flagged; `/dev/shm` is. `confirm` reaches `SHIP_READY` only when the check ran, or with an explicit `--no-file-access-check` waiver. Timed runs also hash the candidate's stdout; output that differs from the frozen output ends timing with `TIMED_OUTPUT_CHANGED`.
   - `--revert-on-reject` restores tracked git edits back to the last clean/promoted checkpoint on failure (refuses if tracked files were dirty at `hunt` or if git `HEAD` moved).
   - If a valid algorithmic change legally alters output bytes (e.g. different valid compressed bitstream), pass `--verify "<roundtrip check>" --allow-different-output`; never waive exact output parity without a strong semantic `--verify` oracle.
   - Inspect progress anytime with `./scripts/cpu-xray status <session_dir>`.
   - **Startup-dominated commands:** when one run takes tens of milliseconds, run `./scripts/cpu-xray startup -- <cmd>` first. If imports or dynamic loading dominate, optimize those (lazy imports, fewer shared libraries) before touching the hot loop.
   - **Inputs and short runs:** `hunt --stdin FILE` freezes a read-only copy of the input in the session and feeds it to every run (commands without `--stdin` read an empty stdin). For runs under ~80 ms, `hunt` picks `--batch N` (N runs per timed sample, ≈300 ms) and stores it; override with `--batch`.
   - **Hosts without hardware counters:** pass `--rounds 6 --evidence cpu-time` (optionally `--max-rounds 40` to keep sampling until the corrected interval is decisive; the before control grows with it, and plain `--rounds 24` suits a noisy VM and `confirm`). This is a weaker, separately named tier: success reports `ACCEPTED_CPU_TIME` and `accepted_tier: cpu_time` (exit 0), never `ACCEPTED`. It needs both A/A controls, hypervisor steal ≤ 10% (above 2% it raises the required bound by 2 × the excess), a CPU-time paired interval whose lower bound clears both the threshold and the A/A drift, and a wall-time co-gate. Say "accepted on CPU-time evidence" when reporting such results.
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
          --rounds 6 --wait-quiet-seconds 30
        ```
        `confirm` independently re-verifies cumulative speedup vs original frozen `baseline/<exe>` (with 95% CI, RSS, and energy), verifies parity (byte-exact or the same `--tolerance`) + `>= 0.98x` non-regression on every `--held-out` workload, runs every `--test-cmd`, blocks `SHIP_READY` when the promoted build command drifted unless re-acknowledged with `--allow-build-change`, writes `<session>/confirm/confirm_brief.md`, and exits `0` only on `SHIP_READY`.

        For an upstream PR, export the evidence instead of retyping it: `./scripts/cpu-xray report <session_dir> --export-pr /tmp/pr-dossier` (or `confirm ... --export-pr`) writes `candidate.patch` (scoped to iteration history) and `PR_SUMMARY.md` (verdict, ABBA/held-out/test tables, correctness mode, recipe status, limitations) with absolute paths sanitized; it refuses an existing, symlinked, or session-overlapping directory and flags stale confirmations.
