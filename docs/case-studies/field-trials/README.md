# Field trials: Rust, Zig and Python

cpu-xray was run end-to-end on three open-source projects on a 4-vCPU KVM guest
(Intel Emerald Rapids, no hardware PMU: perf samples the `cpu-clock` timer and
`abba` reports advisory task-clock CPU time). Each trial: `discover`
(functions), `discover --instructions` + `analyze-simd`, `simulate`
(Cachegrind), a candidate change, then `abba --control` timing. Every problem
cpu-xray had along the way was fixed in the tool; the fixes are listed per
trial.

| Project | Language | Workload | Candidate | Result (CPU time, 95% paired interval) |
|---|---|---|---|---|
| [rust-base64](https://github.com/marshallpierce/rust-base64) 0.23.1+ | Rust | decode 64 KiB × 4000 | one validity check per 8 bytes | **1.14× faster** [1.096, 1.138] |
| [zigimg](https://github.com/zigimg/zigimg) (Zig 0.17.1) | Zig | decode 1600×1200 PNG × 6 | slicing-by-8 IDAT CRC-32 | **1.09× faster** [1.068, 1.094], A/A passed |
| [Python-Markdown](https://github.com/Python-Markdown/markdown) 3.11.4+ | Python 3.13 | render 400-section doc × 3 | snapshot inline-pattern registry | **no resolvable change**: 1.009× [0.990, 1.047], A/A control failed |

All candidates produce byte-identical output and pass the projects' own test
suites (rust-base64: 285 tests; zigimg: 527 tests with the fixture suite;
Python-Markdown: 1158 tests, same results as the baseline). The patches are in
this folder; they were not submitted upstream.

## Rust: rust-base64

**Found.** `discover` ranked `decode_chunk_8` (57%) and `encode_scalar_tail`
(39%) correctly, but the next rows were `<u64>::swap_bytes`,
`core::ptr::copy_nonoverlapping` and `<usize>::checked_sub`: inlined Rust
`core` helpers that are not actionable on their own. `analyze-simd` left 100
of 495 instructions (`movzbl`, `bswapq`) unclassified and proposed nothing
but a generic "memory" experiment for a scalar byte-table decoder, the
textbook SIMD case. `abba` called a 2.3× regression `CPU_TIME_NOISY`, and with
`--control` it never measured the candidate, because the hardware A/A cannot
pass without a PMU.

**Fixed in cpu-xray.**

- Inlined toolchain-library frames fold into the calling project function at
  its call-site line (`incl. inlined …`).
- Added the missing x86 scalar mnemonics, and `stack` now means a stack *base*
  register: `(%r14,%rbp)` had been counted as a stack access.
- Added small-table lookup detection, which yields the `simd_byte_table_lookup`
  recommendation: `pshufb`/`vpermb` here.
- The paired interval now decides CPU-time verdicts.
- On PMU-less hosts, `--control` judges A/A runs on CPU time.
- `simulate --base/--cand` now prints a table instead of raw JSON.
- Rust sources show as `src/slice/mod.rs` and are marked `[lib]`, instead of a
  bare `mod.rs`.

**Candidate.** `decode_chunk_8` branched on every decoded byte. Valid morsels
are 0–63 and invalid is 255, so the patch ORs the eight lookups and checks once,
finding the exact error position only on a cold path. The first version used
`array::map`. `simulate` showed it executing 1.84× the instructions
(`array/mod.rs`, `manually_drop.rs` rows) and `abba` measured it 2.3× slower.
Explicit lookups fixed that:

| | Baseline | Candidate |
|---|---:|---:|
| Instructions (Cachegrind, decode × 300) | 184.7 M | 163.4 M (0.885×) |
| Conditional branches | 28.2 M | 5.3 M (0.187×) |
| Median CPU time, decode × 4000 (150 ABBA rounds) | 137.3 ms | 120.2 ms |

A/A controls, before and after: [0.989, 1.024] and [0.992, 1.035]. Both
contain 1.0.

Still open: `analyze-simd` also flags the encoder's `table[(w >> k) & 0x3f]`
loop as a byte-table lookup. A SIMD base64 codec (`vpermb` on AVX-512 VBMI,
`pshufb` range tricks on AVX2) is the larger opportunity, but it was not
attempted here.

## Zig: zigimg

**Found.** Every hotspot row had location `-`: Zig executables carry no GNU
build-id by default, the ELF reader rejected the image, and discovery silently
fell back to perf symbols. `simulate` failed with "exit code -4": Zig targets
the native CPU, here AVX-512, which Valgrind cannot run. Once those were
fixed, `analyze-simd` called Paeth row indexing (`row[x]`) a byte-table
lookup, and it missed the CRC loop. That loop uses 32-bit entries, its index
is the low byte of the CRC state, and timer samples skid off the `xor` onto
the next store.

**Fixed in cpu-xray.**

- Function hotspots now read images without a build-id and warn
  `BUILD_ID_MISSING` with the Zig fix (`exe.build_id = .fast`).
- A saved capture whose recorded build-id no longer matches the file on disk
  falls back to symbols with `ARTIFACT_IDENTITY_MISMATCH`.
- Zig `lib/std` frames fold like Rust's `core`.
- Lookup detection now requires a data-derived index: a loaded byte, a mask
  below 256, or a byte zero-extend. Array indexing by a loop counter no longer
  counts.
- Table *recurrences* (CRC shape) are detected and get
  `simd_table_recurrence` (slicing-by-N, PCLMULQDQ, CRC32 instructions).
- Lookup categories tolerate two instructions of sample skid.
- A SIGILL under Valgrind now names AVX-512 and the rebuild flags.

**Evidence.** `discover`: inflate (Zig std) 64% inclusive, `defilter` 28%,
and CRC-32 inlined into zigimg's IDAT reader 10%. `analyze-simd` on the
reader: `simd_table_recurrence`, 7.5% of the workload, with the state stored
back to memory after every byte.

**Candidate.** zigimg computes the IDAT CRC with `std.hash.Crc32`, a
byte-at-a-time table loop. The patch adds a slicing-by-8 CRC-32 (comptime
tables, state in a local) for the IDAT reader, plus a test against
`std.hash.Crc32` for every length 0–299, including split updates.

| | Baseline | Candidate |
|---|---:|---:|
| Instructions in the CRC (Cachegrind, x86-64-v3 build) | 38.6 M | 20.1 M |
| Total instructions | 905.5 M | 887.0 M (0.980×) |
| D1 read misses (8 KiB of tables) | 0.58 M | 0.71 M |
| Median CPU time, PNG × 6 (60 ABBA rounds, native build) | 426.5 ms | 390.2 ms |

A/A controls: [0.970, 1.003] and [0.992, 1.011]. The gain is larger than the
instruction delta because slicing breaks the eight-step load→xor dependency
chain per 8 bytes. Instruction counts do not show that; timing does.

## Python: Python-Markdown

**Found.** `discover -- python3 bench.py` ranked `_PyEval_EvalFrameDefault`
(38%), `sre_ucs1_match`, `_PyObject_Malloc` and `PyObject_GenericGetAttr`:
true, but useless to a Python developer, with no Python function names
anywhere.

**Fixed in cpu-xray.**

- A CPython ≥ 3.12 target is profiled with perf maps (`PYTHONPERFSUPPORT=1`).
- `--call-graph auto` picks frame-pointer unwinding for it: DWARF unwinding
  stops at the perf trampolines (32 Python frames versus 827 in the same
  window).
- Each sample is charged to the innermost Python function, with the native
  code beneath it listed as `running: (bytecode)`, `sre_ucs1_match`, and so
  on. The caller column shows the next Python frame up.
- `/tmp/perf-<pid>.map` files are removed afterwards unless `--trace-output`
  needs them.
- Anonymous and JIT mappings are no longer opened as files.

**Evidence.** After the fix, 99.7% of samples landed in Python functions:

| Function | Exclusive | File |
|---|---:|---|
| `InlineProcessor.__applyPattern` | 19.5% | treeprocessors.py |
| `InlineProcessor.run` | 6.5% | treeprocessors.py |
| `Registry.__getitem__` (caller `__handleInline`) | 4.9% | util.py |
| `_serialize_html` | 4.8% | serializers.py |
| `TableProcessor._split` | 4.6% | tables.py |

**Candidate.** `__handleInline` indexes `self.inlinePatterns[i]` on every loop
iteration. `Registry.__getitem__` re-checks the sort order and key type on
each call. The patch takes one sorted snapshot (`list(self.inlinePatterns)`)
per call.

**Result.** 50 ABBA rounds with A/A controls, pinned to one CPU:

| | CPU-time ratio | 95% paired interval |
|---|---:|---|
| A/A control before | 1.037 | [1.005, 1.061]: **failed** (excludes 1.0) |
| Candidate vs baseline | 1.009 | [0.990, 1.047] |
| A/A control after | 0.979 | [0.972, 1.012]: passed |

Run-to-run variation was 14% (CPython in this VM). The before control
found a 3.7% "difference" between two identical copies, so cpu-xray
reported `CPU_TIME_CONTROL_FAILED` rather than a speedup. That is the
right call: the candidate's interval spans 1.0, and any real gain is below
what this host can resolve (about 3–6%, the controls' widths). The
indexing overhead was real, but `Registry.__getitem__` was only 4.9% of
the samples, and the snapshot removes part of that.

This trial tested the profiler more than the optimization. Before the
fix, `discover` could not name a single Python function. After it, the
ranking pointed at the right code. The comparison then refused to claim a
win that the noise could not support.

## What still limits cpu-xray here

- Without a PMU, every timing verdict is advisory CPU time. Bare-metal
  hardware counters are needed for the acceptance gate.
- Perf maps give Python functions, not lines.
- The lookup and recurrence detectors match straight-line patterns. They do
  not prove a constant table or loop independence.
- Paeth defiltering (28% of PNG decode) got only the generic memory
  recommendation. Its per-pixel dependency needs a domain-specific rewrite
  (processing channels in parallel), which no current detector suggests.
