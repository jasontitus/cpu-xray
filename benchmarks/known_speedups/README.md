# Known-speedup corpus

Small C programs, each with a known bottleneck (`slow.c`) and a known fix
(`fast.c`). `run_corpus.py` uses them to measure cpu-xray itself:

| Question | Metric |
|---|---|
| Does `hunt` point at the right function? | hotspot hit rate (expected function ranked #1) |
| Does `iterate` accept a real fix? | fix accept rate at the chosen evidence tier, with exit status 0 |
| Does `iterate` stay quiet when nothing changed? | A/A false accepts (`--allow-unchanged-binary` against the promoted fix) |

```bash
python3 benchmarks/known_speedups/run_corpus.py                       # all cases, evidence auto
python3 benchmarks/known_speedups/run_corpus.py --cases strlen_loop --aa-runs 5 --json /tmp/corpus.json
python3 benchmarks/known_speedups/run_corpus.py --hunt-only           # hotspots only, e.g. on a virtual Mac
```

`--evidence auto` uses hardware counters when `cpu-xray doctor` reports them
and the CPU-time tier otherwise. Each case takes about a minute. The exit status
is 0 only when every hotspot is found, every fix is accepted and no A/A run is
accepted.

| Case | Expected function | What it exercises |
|---|---|---|
| `strlen_loop` | `upcase` | Cost inside libc (`strlen`) that must be charged to the calling project function |
| `quadratic_distinct` | `count_distinct` | Algorithmic fix; the fix calls `qsort`, which calls back into the project |
| `column_major` | `sum_matrix` | Cache-hostile traversal: the time win is larger than the instruction win |
| `invariant_call` | `checksum` | Redundant recomputation the compiler cannot remove |
| `small_redundant_pass` | `fnv_hash` | A ~8% win: the gate's power near the threshold |

The empty `asm volatile` statements keep the compiler from hoisting the
repeated calls itself, which would erase the bottleneck before cpu-xray sees it.

## Adding a case

Create a directory with `slow.c`, `fast.c` (same output, byte for byte) and
`case.json` (`function`, `expected_regime`, lowercase `advice_keyword`, `lesson` and optional `args`). Mark the function
`__attribute__((noinline))` so it keeps its name, and keep one run of
`slow.c` under about one second so the Valgrind fallback stays affordable.
A false accept rate is only meaningful over many A/A runs: use `--aa-runs 20`
or more before quoting one.

## Advice score

Each case declares an expected regime and a keyword for the first recommendation.
The runner records the actual recommendation and reports `advice_hit_rate` separately
from timing. A hit requires the expected top hotspot, regime and action. Unit tests
also compile the slow and optimized sources and check that the same diagnosis
does not persist after the known fix.
