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

Use [`cpu-xray`](cpu-xray) as the profiler, compiler-forensics engine and acceptance gate. Never guess hotspots or claim a speedup from uncalibrated single-shot wall times: a speedup is real only when `iterate`/`confirm` accepts it.

## Fast path: one CLI workload

Use this when the user names a command to speed up (`zstd -19 x.txt -o x.txt.zstd`, `./tool bench data.bin`). Full detail for every step: [references/AUTOPILOT.md](references/AUTOPILOT.md).

1. **Check the host.** `cpu-xray doctor` says whether hardware counters, `perf` and Valgrind work, and which evidence tier `iterate` can reach. If one run takes tens of milliseconds, also run `cpu-xray startup -- <cmd>`: when imports or dynamic loading dominate, fix those first. If the brief flags peak-RSS growth or the profile is full of `malloc`/`free`, run `cpu-xray memory -- <cmd>` to see allocation sites. If it flags a mostly-waiting run (CPU time well below wall time), run `cpu-xray syscalls -- <cmd>`.
2. **Profile.** `cpu-xray hunt -- <cmd> [args]` (options: `--repo`, `--build`, `--verify`, `--stdin FILE`, `--batch N`, `--output-file`, `--case "<other args>"` for extra inputs checked for parity every iteration). It freezes the baseline binary and outputs, profiles, extracts the #1 hotspot and writes `<session>/turn1_brief.md`.
   - Never use input-deleting or in-place flags (`gzip` without `-k`, `zstd --rm`); `hunt` refuses them.
   - Aim for 0.3–2 s per run. Shorter runs are batched automatically (`--batch`); `--stdin` freezes a read-only copy of the input.
   - Without `perf`, hotspots come from Callgrind instruction counts (instruction share, not time share).
   - Go programs: profile with `go test -bench <name> -cpuprofile cpu.pprof` (or `pprof.StartCPUProfile`), then `cpu-xray pprof cpu.pprof` ranks project functions; use `hunt` on the built binary for timing.
3. **Edit and measure, one hypothesis at a time.** Read the brief and session history. For a saved experiment, use `cpu-xray rank-hypotheses search.json` to review alternatives. Make one falsifiable change in the hot code (see [REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md)), then:
   ```bash
   cpu-xray iterate <session> --hypothesis "<one line>" --rounds 6 --revert-on-reject --promote
   ```
   It rebuilds, checks exit code, stdout and output-file parity before timing, runs A/A-controlled ABBA against the current incumbent, and writes `turn2_brief.md`. Exit 0 means accepted.
   - **No hardware counters (most VMs):** add `--rounds 6 --evidence cpu-time` (optionally `--max-rounds 40`). Success is `ACCEPTED_CPU_TIME`, a weaker, separately named tier; say "accepted on CPU-time evidence" when you report it.
   - Output that legitimately changes needs a semantic `--verify` plus `--allow-different-output`; last-digit float drift needs `--tolerance`. Never waive parity without an oracle.
   - Without hardware counters, `turn2_brief.md` adds Cachegrind instruction/branch/cache deltas when one run takes ≤ 2 s (`--simulate always|never` overrides). Use them to explain a result, never as acceptance.
4. **Stop** after 3–5 rejections with no new lever, or when the target is below ~10% of the profile. After a win, re-profile: the bottleneck may have moved.
5. **Confirm before claiming anything.** Write an adversarial edge-case script (empty, tiny, odd and SIMD-boundary sizes, degenerate values, error paths) comparing `$CPU_XRAY_BASELINE_BIN` with `$CPU_XRAY_CANDIDATE_BIN`, then:
   ```bash
   cpu-xray confirm <session> --held-out "<other args>" --test-cmd "<project tests>" --test-cmd "<edge-case script>" --rounds 6
   ```
   Use the same `--evidence` as `iterate`. Only `SHIP_READY` (or `SHIP_READY_CPU_TIME`, reported as such) is shippable. Be skeptical of wins above 2x (check the baseline was not handicapped) and below 10% (check code-layout robustness).
6. **Report.** `cpu-xray report <session> --export-pr <new dir>` writes the patch and a PR summary with the evidence and its tier.

## Reporting rules

- Quote the verdict and evidence tier exactly (`ACCEPTED` vs `ACCEPTED_CPU_TIME`, `SHIP_READY` vs `SHIP_READY_CPU_TIME`), with the interval, not just the point speedup.
- A rejected or `SCREENED_*` result is not a speedup. Say what the brief's diagnosis says instead.
- Name what was not tested: other inputs, other CPUs, cold caches, multi-threaded runs.

## Other workflows

- **Library APIs without a CLI, screening matrices, instruction-level forensics:** [references/MANUAL_WORKFLOW.md](references/MANUAL_WORKFLOW.md) (host calibration, `discover`, `extract-chunk`, `analyze`, `c-harness`, `diff-test`, `abba`).
- **Choosing an optimization for a bottleneck regime:** [references/REGIME_PLAYBOOK.md](references/REGIME_PLAYBOOK.md).
