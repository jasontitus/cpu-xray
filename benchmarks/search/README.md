# Searching for faster native kernels

`cpu-xray search` builds and runs a bounded grid of integer C specializations.
It can screen a new implementation, choose an unroll factor, or check how a
different layout behaves when conversion and scratch space count. Each CPU
target has an independent shortlist. The native run uses the executing CPU.

## First run

Use an x86-64 or Arm64 Linux or macOS host. Put Clang with AddressSanitizer
and UndefinedBehaviorSanitizer, llvm-nm and llvm-size on PATH. The example
runs used Clang 19. From an installed wheel or checkout run the following.

```sh
cpu-xray doctor
cpu-xray search s16 --out run-s16
cpu-xray search q4 --max-text-bytes 768 --max-scratch-bytes 0 --out run-q4
cpu-xray search run-q4 --report
```

Output and initialization directories must be new. To test other axes,
make a copy, edit its three files and use the directory as the recipe.

```sh
cpu-xray search q4 --init kernels
cpu-xray search kernels --rounds 64 --batch-ms 4 --out rerun
```

The optional Linux user-mode emulator path needs LLD and the corresponding
`qemu-aarch64` and/or `qemu-x86_64` commands. Use a recent QEMU that supports
`-one-insn-per-tb` and `-dfilter`. The example below used QEMU 10.0.13.

```sh
cpu-xray search s16 --emulate neoverse_v2,intel_haswell,m2_max --out matrix
```

Each profile supplies Clang's target CPU. The executable uses a freestanding
Linux ABI, even for Apple code generation. QEMU uses `max` with one 128-bit
SVE vector quadword on Arm. Unsupported instructions can reject a candidate.
QEMU checks results against the reference, records dispatches within both
function ranges and repeats the selected trace. Ranking uses the lowest
reference/candidate instruction ratio over the training lengths. A guest
shortlist requires fewer instructions on every size and a repeatable trace.
These counts omit cache behavior, real execution times and OS-specific ABI
effects. They cannot verify that a binary will run on a particular product.
Run the recipe natively on each deployment host.

## What is measured

* **s16** computes the low 16 bits of a rounded fixed-point dot using the
  same shift contract as the ESP example. The baseline accumulates in
  64 bits. The search compares modular accumulation, compiler vectorization
  and explicit vectors. It verifies all shifts 0 through 15.
* **q4** uses one byte per two offset-8 weights with low and high nibbles
  representing the two halves of a 32-element tile. The reference uses a
  vectorizable inner loop and avoids outer-loop gather expansion. Candidates
  include fused arithmetic, a temporary expanded weight buffer charged on
  every call, AVX2 and Arm DotProd. The signed dot is returned as a 32-bit
  unsigned bit pattern. No quantization scales or model inference are included.
* The text limit applies to the object code sections. Other sections are
  reported. The scratch limit is the declared temporary buffer at the maximum
  length. Neither limit accounts for stack, alignment gaps or the finished app.
* The native baseline and candidate use the same `-O3` target flags and separate
  translation units. Both release and instrumented binaries run edge probes
  with zero, extreme, seeded and offset inputs. Checks vary scratch contents,
  compare input bytes and check the return value. The timed loop also checks
  every return. This finite test set does not establish equivalence on all inputs.
* A screen uses six alternating ABBA/BAAB rounds per training length. The
  search ranks the weakest 90% paired lower bound across lengths and required
  metrics. Code size breaks exact ties. Identical release binaries with equal
  scratch requirements run once. Elapsed wall and thread CPU clocks are
  required. If cycles are observed they must also pass. On Linux the driver
  reads per-thread user-mode cycles, instructions, cache misses and branch
  misses where permitted. On Apple it attempts process cycles and instructions.
  Unavailable or multiplexed readings do not supply a ratio. The receipt
  includes per-call counts, IPC and feedback where supported.
* Only the selected executable is timed again. Its hash must remain unchanged.
  The repeat includes disjoint lengths, different seeds, offset pointers and
  a new parameter sequence. Baseline versus baseline runs bracket it. Each
  round aggregates up to 32 short interleaved slices before computing one log
  ratio. CPU time and wall time are correlated diagnostics. A two-sided t
  interval uses a family-wise 5% budget split across the three runs, sizes
  and required metrics. Both control intervals must contain 1 and have
  endpoints within 25% of 1. Every lower bound must exceed 1.02 and the
  measured control spread above parity. A failure ends the experiment.
* Each batch reuses the same buffers. This is a single-thread, warm-buffer
  experiment. Use disjoint real data and the release build for `confirm` before
  shipping. A size that wins for one footprint may lose on another.

## Reading the output

`results.json` stores compiler and target flags, source and executable hashes,
per-variant rejection reasons, raw timing quartets, the three confirmation
windows, instruction counts and selections. The first four rows have order
ABBA, the next four BAAB, and so on. A and B denote the reference and the
candidate. Their order in each `per_call` pair stays fixed. Larger timing
ratios favor B.

| Verdict | Interpretation |
|---|---|
| `local_region_gain` | The local region passed timing controls. Inspect `local-candidate.c`. |
| `provisional_region_gain` | The region passed, but the host exceeded CPU X-Ray's VM steal limit. Recheck `local-trial.c` on a quiet host. |
| `inconclusive` | Read `reasons` for noise, missing counters, or a possible regression. |
| `no_screen_gain` | No eligible variant cleared the screening threshold. |
| `no_eligible_candidates` | Check tools, budgets, target compatibility and diagnostics. |
| `guest_instruction_reduction` | Emulated work fell for every size. Verify on a board or CPU. |
| `no_holdout_gain` or `unstable_trace` | The guest selection failed its second check. |

Exit status 0 indicates a completed search, including a negative finding.
Status 2 indicates an input/tool failure or a target without eligible candidates.
These experiments always set `ship_ready` to false. They never apply code to
a project or add a training record. The existing `optimize --robust`,
`autotune --robust` and release workflows keep their own acceptance rules.

## Custom recipe contract

Use trusted code only. The CLI executes compiled C directly and cannot
sandbox it. Use one self-contained C file per function. The signature below
applies to both, changing the reference's name to `reference`.

```c
uint32_t kernel(const uint8_t *a, const uint8_t *b, unsigned n,
                unsigned parameter, uint8_t *scratch);
```

`reference.c` must work without scratch. Both functions must be deterministic
and leave the input bytes unchanged. Include `stdint.h`. Use only freestanding
headers and builtins. Guest counting requires leaf functions. The harness owns
input generation and expects any supported length, including zero, to be valid.

In `search.json`, set `multiple` to the tile size and `alignment` to a power
of two up to 64. The two entries in `bytes_per_element` must each yield a whole
number of bytes per tile. Use distinct positive multiples of the tile in
`train` and `holdout`. `parameters` supplies unsigned values for the fourth
argument. Each group has a lowercase `id`, optional integer
`scratch_per_element`, and `axes` of uppercase integer macros. The Cartesian
product within each group is compiled separately, up to 64 variants total.
Use conditional compilation in `kernel.c` for the algorithms you want to
compare. Source generation is bounded by the choices in the recipe.
