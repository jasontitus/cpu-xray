# Optimization effectiveness follow-up

The [original review](OPTIMIZATION_EFFECTIVENESS_REVIEW.md) describes tree
`c2352de`. This note records what changed and what still needs measurement.

## Does the profiler suggest the right optimization?

The five [known-speedup cases](../benchmarks/known_speedups/README.md) now
specify the expected diagnosis and a keyword in the first recommendation.
All five slow programs produced the expected advice in local full dossiers.
The regression tests also compile each fast implementation and check that the
same diagnosis goes away.

| Case | First change to investigate |
| --- | --- |
| `column_major` | Interchange the loops to walk consecutive elements |
| `invariant_call` | Cache the repeated result at the caller |
| `quadratic_distinct` | Sort before counting distinct values |
| `small_redundant_pass` | Reuse the first pass's result |
| `strlen_loop` | Check whether the length can be computed once |

The corpus runner reports `advice_hit_rate` separately from speedup acceptance.
A hit requires the expected top hotspot, regime and first recommendation.
A dossier checks advice in isolation. It cannot establish a measured speedup.

The classifier now considers address strides (fixed widths, loop-invariant
run-time row widths, and row-pointer arrays across fixed SIMD, scalable SVE
`@llvm.vscale`/`@llvm.stepvector` loops, and byte-array struct GEPs), calls,
repeated work and inner loops. Process IPC and peak RSS give context. Neither
identifies the cache footprint of a specific loop. Unknown working sets stay
unknown. A loop with calls can yield useful advice even when LLVM MCA cannot
rank it reliably.

## What counts as a win?

Hardware `iterate` and `confirm` default to six ABBA rounds. Controlled runs
with at least five rounds use paired Student-t intervals on log ratios.
The default lower bounds must clear 1.02× for cycles and 1.01× for wall time.
Both must also clear the larger drift margin measured across the two baseline
controls. Control drift above 25% invalidates the comparison. The report
shows the interval and required gain so a noisy run can be distinguished
from a measured regression.

A quiet host, known hardware counters, adequate performance-core residency
and fixed work are still required. On macOS, run the measured executable
directly. Child CPU time means the parent counters miss work and the
comparison cannot establish a hardware win. Short screens cannot authorize
`--apply-winner`.

The headless driver requires an explicit model destination and a usable
benchmark setup. Tuning constants are optional. Before promotion or rollback
in Git, CPU X-Ray checks the captured patch bytes, digest, tracked state and
reverse applicability. A stale or unreadable patch stops the operation.

## How to reproduce the checks

Run from the repository root with Clang and its sanitizer runtimes available.

```sh
PYTHONPATH=src:tests python3 -m unittest test_optimization_review test_harness_review test_python_profile
PYTHONPATH=src python3 -m cpu_xray.cli dossier --source benchmarks/known_speedups/column_major/slow.c --function sum_matrix --cpus m1_ultra --phase full
python3 benchmarks/known_speedups/run_corpus.py --aa-runs 3 --json /tmp/cpu-xray-corpus.json
```

The last command runs live timing and can take several minutes per case.
Use a quiet host. The push workflow runs the unit and integration suite.
The separate live corpus job runs on manual dispatch.

The verification harness checks seeded inputs with varied alignment and
the actual benchmark data before timing. Standalone C kernels and unsealed
single-call C/C++ comparisons use separate ASan and UBSan instrumentation
in a verification build. Only optimized binaries supply timing. Sealed
compilations keep their recorded flags. Rust uses the seeded checks without
the C instrumentation.

## Remaining limits

The load average can still include the benchmark's own threads. The current
gate keeps the residency floor and reruns both controls. The corpus covers
five C examples. Broader language coverage, automatic candidate re-profiling,
multi-file model edits and combining small gains remain follow-up work.
