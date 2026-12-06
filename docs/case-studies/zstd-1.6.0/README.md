# Case study: zstd 1.6.0 on a PMU-less Linux VM

Goal: use CPU X-Ray to find and validate optimizations (including SIMD) in
zstd v1.6.0 (tag `v1.6.0`, commit `916e8e7`), and record what the tool did and
did not establish.

## Host

- 4-vCPU KVM guest, Intel Emerald Rapids (family 6, model 207), AVX-512/BMI2.
- No hardware PMU exposed to the guest: `perf_event_open(cycles)` fails, while
  `cpu-clock` and `task-clock` work.
- gcc `-O3 -g`, the default zstd Makefile flags; Silesia corpus (12 files, 212 MB).

## Evidence chain

| Step | Command | Finding |
|---|---|---|
| Hotspots | `discover -- zstd -3 …` | `ZSTD_compressBlock_doubleFast_noDict_generic` ≈ 44% exclusive; the hottest line is `zstd_double_fast.c:213` |
| Exact PCs | `discover --instructions` | 17% of samples on `movl (%r12,%rdx,4),%esi` (hash-table load at line 213); callers verified through `callq *%rax` |
| Simulation | `simulate -- zstd -3 …` | line 213 has a 97% simulated D1 read-miss rate; `ZSTD_count` mispredicts 18–30% at its 8-byte exit branches |
| Decode simulation | `simulate -- zstd -d …` | `if (ofBits > 1)` (repeat vs new offset) mispredicts 23%; the `ZSTD_wildcopy` 16-byte exit mispredicts 12% |
| Candidate screen | `simulate --base … --cand …` | instruction, branch and mispredict deltas per function |

## Candidates

All candidates were checked for bit-identical compressed output against the
baseline (levels 1, 3, 6, 12 and 19 on all 12 files) and for round-trip
decoding.

| Candidate | Simulated effect | Timing | Outcome |
|---|---|---|---|
| v1: issue next long-hash probe early + prefetch match | — | paired CPU time 0.949 [0.928, 0.969] | **rejected** (regression) |
| v2: SSE2 16-byte `ZSTD_count` from the first byte | mispredicts −11%, instructions +2.5% | parity | rejected (no net gain) |
| v3: scalar first word, then SSE2 16-byte continuation | mispredicts −2.9%, instructions +0.01% | below resolution | kept |
| v4: branchless offset decode (masks) | mispredicts −40%, instructions +22% | 0.916 [0.900, 0.933] | **rejected** (regression) |
| v5: 32-byte first step in `ZSTD_wildcopy` | decode mispredicts −15%, instructions +0.6% | below resolution | kept |

The v2 attempt also exposed a bug that round-trip testing missed. The vector
loop fell through into scalar code that assumed `pIn == pStart`, so match
lengths came out shorter. Decoding still succeeded, because shorter matches are
valid; the bit-identical output check caught it.

## Result for the kept patch (v3 + v5): `zstd-count-wildcopy.patch`

The patch is measured with `abzstd.c`, which links both libraries into one
process with renamed symbols, interleaves ABBA every few milliseconds, and keeps
the best thread CPU time per side. Results are geomeans over 12 Silesia files at
level 3, 4 repeats, averaged over both link orders and corrected by an A/A run
built the same way:

| | Mean gain | Per-repeat | Verdict |
|---|---:|---|---|
| Compression | **+1.0%** | +2.8, −0.5, +0.9, +1.0 (sd 1.4) | not significant |
| Decompression | **+0.7%** | +1.4, 0.0, +0.45, +1.0 (sd 0.6) | weak (≈2.3 SE) |

Process-level paired CPU time (`pbench.py`, 240–300 pairs) agrees in direction
but its intervals include parity: level 3 ×1.005, level 1 ×1.012,
decompression ×1.015. The patch passes zstd's `fuzzer` and `zstreamtest` under
ASan and UBSan.

**Conclusion:** there is no benchmark improvement that can be claimed with
confidence on this host. The kept patch is a small, low-risk change that is
deterministically better under simulation, and indicatively 0.5–1% faster. It
should be confirmed on bare metal with hardware cycles (`abba --control`)
before it is proposed upstream.

## Measurement lessons

1. Identical binaries varied 17% in user CPU time run to run. Back-to-back
   pairing reduced the interval to about ±1.5% only after a few hundred pairs.
2. Code placement alone was worth ±2.7% at compression: the same library
   linked first or second in the binary.
3. Cachegrind's simple branch predictor overstated the value of removing
   branches (v4). Treat simulated mispredict savings as hypotheses.
4. Pinning zstd to one CPU serializes its async-I/O writer thread; pin a CPU set.

## Reproduce

```bash
# two-library in-process A/B (both link orders)
./build.sh /path/zstd-base /path/zstd-cand ./ab && SWAP=1 ./build.sh /path/zstd-base /path/zstd-cand ./ab_swap
taskset -c 2 ./ab 3 15 silesia/*; taskset -c 2 ./ab_swap 3 15 silesia/*
# paired process CPU time
python3 pbench.py 40 2,3 ./zstd_base ./zstd_cand c -3 -- silesia/mozilla silesia/dickens
```
