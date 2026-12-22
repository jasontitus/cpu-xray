# Case study: lz4, lz4r and zstd on a Tiger Lake laptop

Goal: run the `hunt` → `iterate` → `confirm` loop on three codecs, keep only
what it accepts, and fix whatever in CPU X-Ray got in the way.

## Setup

- Intel Core i7-1165G7 (Tiger Lake, 4 cores / 8 threads), Linux 7.3, `perf`
  7.3 with `perf_event_paranoid=2`, GCC 16.2.1, clang 23.1.5, Rust 1.100.1.
- A laptop with a desktop session running, so timing is noisier than on a
  dedicated host.
- Baselines: lz4 `0774d055` and zstd `539a64c4` (both `dev`), lz4r `771812f`.
  C builds use `-O3 -g`; lz4r uses `cargo build --release`.
- Inputs come from the Silesia corpus. `mix.bin` is dickens, samba, xml, mr,
  ooffice and reymont concatenated (60 MB). `tune.bin` is 3.5 MB: the start
  of samba, dickens and xml. The held-out files are osdb, webster and nci.

## Confirmed results

`confirm` of the final patches against the frozen baselines (95% intervals in
brackets). Output was byte-identical in every comparison.

| Project | Workload | Cycles | Wall | Held-out cycles, same operation |
|---|---|---|---|---|
| lz4 | `-d` | 1.294x [1.286, 1.305] | 1.207x [1.190, 1.210] | 1.270x–1.334x |
| lz4r | `d -t 1` | 1.130x [1.127, 1.135] | 1.054x [1.042, 1.060] | 1.121x–1.185x |
| zstd | `-19 --single-thread` | 1.127x [1.115, 1.133] | 1.121x [1.103, 1.132] | 1.132x–1.193x |
| zstd | `-13 --single-thread` | 1.077x [1.054, 1.091] | 1.070x [1.047, 1.089] | 1.080x–1.140x |

All four ended `SHIP_READY`, but both zstd rows are second runs:

- `-19`: the first run was `NEEDS_WORK`. The primary passed (1.174x cycles),
  but a level-13 case this patch does not touch was too noisy to clear.
- `-13`: the first run was `NEEDS_WORK` with a CV of 10.7%. The run in the
  table was pinned to one CPU. Its baseline already contains the `-19`
  patch. This is the least certain result; `confirm` also advises checking
  a gain this small against code layout, which was not done.

## What changed

- **lz4** ([patch](lz4-xxh32-scalar.patch)): GCC vectorized the four XXH32
  lanes. Baseline SSE2 has no 32-bit low multiply, so each became two
  `pmuludq` plus shuffles, and about 45% of the decompressor's sampled cycles were
  in that code. An empty `asm` keeps the lanes in scalar registers.
- **zstd** ([patch](zstd-opt-lazy-prefetch.patch)): the binary-tree match
  finders prefetch the hash cell four positions ahead, and the tree node and
  match two ahead. The optimal parser prices a match's offset once instead of
  once per length.
- **lz4r**: single-threaded frame decoding writes into one zeroed buffer
  instead of zero-filling before every block, hashes each block while it is in
  cache, and drops the per-lane bounds checks in XXH32.

## Every iteration

Each project got four iterations, then the tool was improved, then lz4 and
lz4r got one more each and zstd two more.

| Project | Hypothesis | Verdict |
|---|---|---|
| lz4 | Keep XXH32 scalar | accepted, 1.312x cycles |
| lz4 | Prepare XXH32 input products with SSE2 | rejected, near parity |
| lz4 | HC: skip the backward count when it cannot help | rejected, 1.003x |
| lz4 | HC: merge two unpredictable branches | regression, 0.969x |
| lz4 | Branch-free match length | regression, 0.776x |
| lz4r | Hash as blocks are decoded | rejected, 1.011x |
| lz4r | Decode in place with one worker | accepted, 1.092x; redesigned after review |
| lz4r | HC: merged branch | rejected, 0.995x |
| lz4r | Fixed-size XXH32 stripes | uncertain, then accepted on a 12-round repeat, 1.035x |
| lz4r | Branch-free match length | regression, 0.880x |
| zstd | `-3`: force inlining | rejected |
| zstd | `-19`: look-ahead prefetch | accepted, 1.054x |
| zstd | `-19`: hoist the offset price | accepted, 1.077x |
| zstd | `-19`: prefetch both children | rejected, 1.002x |
| zstd | `-13`: look-ahead prefetch | uncertain, then accepted on a repeat, 1.081x |
| zstd | `-19`: SSE2 price comparison | rejected, 0.985x |

One further zstd iteration tested nothing: the patch had not been applied, and
`iterate` reported `NOOP_BUILD`. It was repeated.

## Lessons

- **Mispredicts are not automatically worth removing.** The branch-free match
  length removed mispredicts and was up to 22% slower in throughput. The
  predicted branch let the next lookup start early; without it, every step
  waited for the previous one.
- **Read the release binary.** The forensics rebuild uses clang, which did not
  show the code GCC had generated for lz4. This is why `hunt` now measures the
  frozen binary itself (`bottleneck.py`).
- **Review found what timing did not:** an lz4 version that hashed about 3x
  slower under `-Os`, an lz4r version whose peak allocation was 201 MB for a
  64 MB frame (now 67 MB), and a zstd pointer formed past the end of the input.

## Costs and limits

- zstd at the affected levels is about 2–4% slower on 1 KB inputs and 1–2.5%
  slower at 16 KB; at 128 KB there is no difference. The prefetches only help
  once the tables outgrow L2.
- lz4r takes about 15 ns (1.2x) longer on 64-byte frames.
- Only this machine was measured. 32-bit, Arm, AMD, hybrid Intel and MSVC
  builds were not tested.
- zstd's `cltools/zstdless.sh` test fails on this host with and without the
  patch. The other project tests that were run pass.
