---
name: cpu-xray
description: >-
  Profile and diagnose CPU-intensive Rust, C, C++, Zig, and Python tools using CPU X-Ray's hardware PMU
  counters, DWARF hotspot attribution, LLVM-IR/ASM/llvm-mca compiler forensics, multi-CPU cache/SIMD cost
  modeling, canary edge-case verification, and palindromic ABBA benchmarking. Use this skill whenever the
  user asks to speed up CPU code, optimize loops or algorithms, vectorize with SIMD/NEON/AVX2/SWAR, reduce
  L1/L2 cache misses or branch mispredictions, or benchmark candidate CPU optimizations.
---

## Bounded native kernel search

Use `cpu-xray search s16 --out trial` or `cpu-xray search q4 --out trial` for
single-thread native dot products. Use `--init DIR` for a custom C recipe,
`--max-text-bytes` and `--max-scratch-bytes` for deployment constraints,
and `--emulate neoverse_v2,intel_haswell` for separate guest instruction counts.
Review `cpu-xray search trial --report`. Treat high-steal timing as provisional.
Use the release workflow below before claiming a workload gain.

## ESP32 project workflow

For the packaged ESP32 kernel experiments, use `cpu-xray esp32 check lab --sweep`
and then `cpu-xray esp32 run lab --sweep` in an exported ESP-IDF environment.
Use `--esp-dsp PATH` for the upstream reference and `--psram` for the S3
matrix test. The host triage and PMU workflow below applies to native host
workloads. For firmware, check the ELF symbol and the measured call path,
measure code size and guest instructions, and use
`cpu-xray esp32 board lab/build/results.json board-uart.log` with a
physical capture for cycles. Keep C5/C6 compile-only comparisons and emulator
results separate from on-board performance evidence.

## Gate 0: Mandatory Pre-Optimization Triage (Never Waste Rounds on Ineffective Optimizations)

Before writing or benchmarking ANY CPU/SIMD/cache/runtime optimization, enforce all 5 checks up front:
1. **Live Call-Path Verification**: Confirm via `hunt` or `discover` that the target function actually executes on the live command (never optimize a dead fallback).
2. **Amdahl's Law Floor (`>= 2%` E2E Share)**: Measure exclusive/inclusive hotspot share first and run `syscalls` if CPU/wall ratio `< 0.7` so I/O or page-fault clamps do not mask compute gains.
3. **Full Shape & Working-Set Matrix + Unified-Memory Quiet Host**: Test prime/odd SIMD-boundary tails (`--canary-cmd` / `diff-test --check-unaligned`) and both cache-resident and DRAM-streaming sizes on a quiet host (on Apple Silicon, wait if a Metal GPU workload holds `gpu-lock` or saturates unified LPDDR5 bandwidth).
4. **Determinism & Exactness**: Enforce byte-exact parity (or explicit `--verify` / `--tolerance`) across every timed sample.
5. **Upstream Open-PR Check**: Run `gh pr list --state open` on upstream before starting repo optimization rounds.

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
   - **No hardware counters (most VMs):** add `--rounds 6 --evidence cpu-time` (optionally `--max-rounds 40`; on a noisy VM plain `--rounds 24` settles more real gains, and `confirm` takes only `--rounds`). Success is `ACCEPTED_CPU_TIME`, a weaker, separately named tier; say "accepted on CPU-time evidence" when you report it.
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

## Autonomous Best-of-`k` LLM Optimization & Split-Quarantined IR Vault

- For a conservative native selection, add `--robust` to `optimize` or offline `autotune`. It ranks accepted variants using the weaker of paired cycle and wall lower bounds and repeats the exact winner on the same workload before applying it or exporting a training trace. Keep a separate held-out test for generalization.
- Run two-stage lazy best-of-`k` (`T = 0.0 -> 0.35 -> 0.55 -> 0.80`) + Turn-2 counterexample/PMU repair against any OpenAI-compatible server (`Sushi`, `mlx-serve`, `vLLM`), with automatic sub-16B unaligned + prime/SIMD-tail canaries and optional split-quarantined IR vault logging (`--emit-xray-trace`):
  ```bash
  ./scripts/cpu-xray optimize path/to/file.rs --function hot_fn --baseline-file path/to/base.rs \
    --model my-local-model --api-base http://127.0.0.1:11434/v1 --k 4 --turns 2 --rounds 6 \
    --emit-xray-trace ~/.xray/ir_vault.jsonl --trace-split train
  ```
- In CLI `hunt` / `iterate` workflows, pass `--canary-cmd '<edge-case script>'` to run adversarial odd/SIMD-tail checks *before* ABBA timing on every iteration rather than waiting until `confirm`.
