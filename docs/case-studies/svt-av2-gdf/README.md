# SVT-AV2 / libavm: GDF inference kernel (encode + playback)

A `cpu-xray` campaign on the AV2 encoder [SVT-AV2](https://github.com/AOMediaCodec/SVT-AV2)
(commit `d1305a9`, v0.1-rc2 era) and the AV2 reference decoder
[libavm](https://github.com/AOMediaCodec/avm) `v1.0.0` (which SVT-AV2 is checked
against). It covers:

- what dominates CPU time in encode and decode;
- one bit-exact kernel rewrite, measured end to end;
- an Amdahl-style estimate of what could move to Metal on Apple Silicon.

**Bottom line**

| | Kernel | Whole decode (x86) | Whole encode (x86) | Apple Silicon (estimated) |
|---|---|---|---|---|
| GDF inference rewrite (AVX2) | **1.56–1.59x** | **~5–6% less CPU time** (1.054x from in-run shares, 1.063x cpu-xray point estimate) | ~0.4% (GDF is ~1.4% of encode) | n/a: the AVX2 kernel is not used there |
| GDF on ARM today (C only, no NEON kernel) | 11–17x slower than AVX2 | GDF = **62%** of decode in a forced-C build | GDF = **13%** of encode in a forced-C build | NEON or Metal GDF: up to ~2.2–2.4x faster decode, ~12% faster encode |

Neither x86 result reached cpu-xray acceptance on this host. The VM's A/A drift was ±14–15%, so the CPU-time gate required a lower bound of 1.135–1.155. The win stands on evidence that does not depend on wall-clock noise: deterministic instruction counts, perf time shares within a run, and a kernel microbenchmark. All outputs were bit-exact.

## Host and builds

- Linux VM, Intel Xeon (Emerald Rapids), 4 vCPU, AVX-512. **No hardware PMU** (perf uses
  `task-clock`), so `iterate` runs with `--evidence cpu-time`.
- Both projects built static, `-O3 -g -DNDEBUG`, no LTO (`SVT_AV2_LTO=OFF`), with `compile_commands.json`.
- Test content from the AOM test-data bucket (`storage.googleapis.com/aom-test-data`):
  `niklas_1280_720_30.y4m`, `niklas_640_480_30.yuv`, `park_joy_90p_{8,10}_420.y4m`,
  `screendata.y4m`.

Workloads:

| Name | Command |
|---|---|
| encode (hunt) | `svtav2 --preset 5 --lp 1 -i niklas_640_480_30.yuv -w 640 -h 480 --fps-num 30 --fps-denom 1 -n 3 -b out.ivf` (~2 s) |
| encode (profile) | `svtav2 --preset 5 --lp 1 -i niklas_1280_720_30.y4m -n 8` |
| decode (hunt) | `avmdec --md5 niklas720_p5.ivf`: 60 frames 720p, preset 5, default CRF, 1.3 Mb/s, ~1.7 s |
| decode (2nd stream) | `niklas720_crf100.ivf`: same clip at CRF 100, 6.2 Mb/s |

Preset 5 is the fastest preset SVT-AV2 currently supports (presets above 5 are mapped to 5). Single-threaded runs (`--lp 1`) are used so that time shares are per-core work.

## Where the time goes (baseline)

### Decode: `avmdec`, 720p, preset-5 stream (leaf-first stage attribution, [`stages.py`](stages.py))

| Stage | Share |
|---|---:|
| Inter prediction (MC, warp, optical-flow MV, refinemv, border pad) | 30.0% |
| Entropy decode / parse | 18.7% |
| **In-loop filter: GDF** | **17.9%** (`gdf_inference_unit_avx2` alone 13.9%) |
| In-loop filter: deblock | 7.5% |
| MV field / projection | 6.1% |
| memcpy/memset/page faults | 5.4% |
| In-loop filter: CDEF | 4.0% |
| In-loop filter: loop restoration | 3.2% |
| Inverse transform + recon | 2.1% |
| Output (8-bit downshift / write) | 2.1% |
| Intra prediction | 1.6% |
| In-loop filter: CCSO | 0.6% |

### Encode: `svtav2 --preset 5 --lp 1`, 720p

The profile is flat: no function above 7%. Mode decision (MD) is about 88% of the time.

| Stage | Share |
|---|---:|
| MD: control / candidate search logic | 23.7% |
| MD: forward/inverse transforms | 13.3% |
| MD: coefficient RD (`optimize_txb`, `cost_coeffs`, quant) | 12.6% |
| MD: intra prediction | 12.5% |
| MD: trellis / TCQ quantization | 10.9% (`av2_trellis_loop_diagonal_st8_avx2` = top function at 6.9%) |
| MD: inter prediction (MC, warp, subpel) | 9.7% |
| MD: distortion (SAD/variance/SSE) | 5.8% |
| In-loop filter search: CDEF 3.8%, GDF 1.3%, deblock 1.2%, LR 0.9% | 7.2% |
| Motion estimation (HME/ME) 1.2%, TPL 1.2%, MCTF 0.3% | 2.7% |
| Entropy coding / bitstream | 0.8% |

Stage shares come from DWARF call stacks with leaf-first, regex-based attribution. Deep `pick_partition` recursion truncates some stacks, so treat these as ±2–3 points.

Other encoder leads that were examined:
- **Trellis kernel:** already fused and hand-tuned upstream.
- **`warp_affine`:** called per block during mode decision; a libaom-derived AVX2 kernel.
- **`memmove`/`memset`:** spread across more than 15 call sites at ≤0.4% each.

None of these offered a lever above the noise floor.

## The change: `gdf_inference_unit_avx2`

GDF, the Guided Detail Filter, is an AV2 in-loop filter. For each pixel it compares 18 pairs of neighboring samples plus 4 Laplacian taps against the center pixel. It clips each difference by a per-class alpha, combines them with per-class weights into three features, quantizes the features, and looks up a coding-error LUT. Both SVT-AV2 and libavm carry the same AVX2 kernel. For every 16 pixels it repeated work that is constant for the whole call:

1. **Weights and alphas reloaded per tap.** For each of the 22 taps it re-broadcast and re-unpacked the per-class alpha and weight vectors. It then used two `blendv` instructions to swap vertical/horizontal weights for odd classes (transposed geometry).
   **Fix:** build the class-parameter registers once per call. The odd-class swap is folded in with `blend_ps(…, 0xAA)`, so a single `permutevar` by class gives the already-swapped value. The bias registers get the same treatment, which also removes the initial accumulator swap.
2. **LUT index through a function pointer.** The index was computed by an indirect call through a function pointer taking `__m256i*` arguments, which forced registers to be spilled to memory on every call.
   **Fix:** specialize the kernel for intra/inter (`is_intra` is a compile-time constant in a force-inlined body). The index `f0·n² + f1·n + f2` is computed with one `madd_epi16` on packed 16-bit feature pairs.
3. **Redundant clipping work.** Each forward/backward pair was clamped and split separately.
   **Fix:** add and clamp before splitting into the 32-bit lane halves. 16-bit lanes are independent, so masking commutes with the add.
4. **Tap offsets recomputed in the loop.** **Fix:** tap offsets are computed once per call.

The patches: [`svt-av2-gdf-inference-avx2.patch`](svt-av2-gdf-inference-avx2.patch) and [`libavm-v1.0.0-gdf-inference-avx2.patch`](libavm-v1.0.0-gdf-inference-avx2.patch). The two files differ only in each project's clang-format style.

### Correctness

- **Randomized differential test** ([`gdf_diff_test.c`](gdf_diff_test.c)): 30,000 random cases covering all 6 QP indices, all 6 reference distances, 8- and 10-bit (`pxl_shift` 2/0), widths 16–128, heights 2–64, and random, saturated, flat or mixed pixels. The new kernel is **bit-identical** to the original AVX2 kernel, with asserts both on and off, in both the SVT-AV2 and libavm copies.
- **Original AVX2 vs C:** these differ only when lap inputs exceed 4096, which production never produces because `gdf_set_lap_and_cls_unit` clips them. This is pre-existing and unchanged.
- **Decoder MD5:** identical on 5 streams (720p ×2, 160×90, screen content, 640×480 preset 3) plus a 10-bit stream.
- **Encoder output:** byte-identical on 8-bit presets 3 and 5, CRF 200, screen content, default multi-threading, and 10-bit input. `cpu-xray iterate` parity was `byte_exact`, including the recorded `--case` inputs.

### Results

**Kernel** ([`gdf_bench.c`](gdf_bench.c), one 64×128 unit, pinned core):

| Kernel | ns/pixel |
|---|---:|
| C reference (this x86 host, `-O3 -mavx2`) | 87–90 |
| original AVX2 | 7.8–7.9 |
| **new AVX2** | **5.0** |

**Whole decode:**

| Evidence | Result |
|---|---|
| perf share of `gdf_inference_unit_avx2` (same 720p stream, in-run) | 13.9% → 9.24%, which implies a 1.59x kernel speedup and **−5.1% decode CPU time (1.054x)** |
| Cachegrind instructions, whole decode, preset-5 stream | **0.9365x** (−6.35%) |
| Cachegrind instructions, whole decode, CRF-100 stream (GDF is a smaller share at high bitrate) | 0.9764x (−2.36%) |
| `cpu-xray iterate --evidence cpu-time` | CPU time **1.063x**; Student-t [0.994, 1.137], bootstrap 95% [1.016, 1.112]; `REJECTED_CPU_TIME_GATE` (A/A drift ±15%, required lower bound 1.155) |
| pinned interleaved ABBA ([`ab.py`](ab.py), 15 quads) | mean 1.046x, ~95% CI [0.994, 1.097] |

**Whole encode:**

| Evidence | Result |
|---|---|
| perf share of GDF inference (720p, 8 frames) | 1.43% → 1.04%, about **−0.4% encode CPU time** |
| Cachegrind instructions, 640×480 3-frame encode | 0.9974x (−0.26%) |
| `cpu-xray iterate --evidence cpu-time` | 1.016x [0.924, 1.117], `REJECTED_CPU_TIME_GATE` (A/A ±14%) |

The decode gain is real but modest. On this VM it is below what the CPU-time gate can resolve. On bare metal with PMU counters the hardware gate should be able to adjudicate it. The encode gain is negligible because the encoder spends ~88% of its time in mode decision, not in-loop filtering.

## Apple Silicon: the bigger story is C-only GDF

Neither SVT-AV2 (`common_dsp_rtcd.c` sets `SET_ONLY_C(gdf_*)` in the `ARCH_AARCH64` block) nor libavm (`specialize qw/gdf_inference_unit avx2/`) has a NEON GDF kernel. **On a Mac, GDF runs in scalar C** in both the encoder and the decoder. To size that, both programs were rebuilt on x86 with *only* GDF inference forced to C. Outputs stayed bit-exact.

| Build | 720p decode, preset-5 stream | 720p decode, CRF-100 stream | GDF share |
|---|---:|---:|---:|
| original AVX2 GDF | 1.60 s | 1.92 s | 13.9% of decode |
| new AVX2 GDF | 1.53 s | 1.74 s | 9.2% of decode |
| **C GDF (what ARM builds get)** | **3.95 s** | **2.67 s** | **62% of decode** |
| encoder with C GDF | | | **13.2% of encode** |

(Decode times are the mean of 3 pinned runs; single runs vary ±5–10% on this VM.)

If the C-to-SIMD ratio carries over to Apple cores (unverified; it needs measurement on a Mac), the current Apple Silicon decoder spends roughly half or more of its time in `gdf_inference_unit_c`. A NEON port of the restructured kernel is the cheapest large win on that platform. The algorithm maps directly to NEON:
- `tbl`/`vqtbl1q` for the per-class parameter permute;
- `smlal`/`sdot` for the weight products;
- scalar or `tbl`-based loads for the error-LUT lookup, since NEON has no gather.

Estimated effect: ~2–2.4x faster decode and ~12% faster encode on Apple Silicon, before any GPU work.

## How much could be Metal kernels?

Apple Silicon has unified memory, so frame buffers can be shared with the GPU without copies (page-aligned, shared-storage `MTLBuffer`). The cost that remains is dispatch and synchronization latency: tens of µs per command-buffer round trip. That rules out anything invoked per block inside a decision loop. It suits work done once per frame (or per superblock row) over the whole picture.

### Decoder (per-stage share from the x86 profile above)

| Stage | Share (x86 AVX2) | Metal fit | Notes |
|---|---:|---|---|
| GDF | 14–18% (≈60% on ARM today) | **Excellent** | Per-pixel, integer, fixed taps plus a small LUT (1–4 KB, fits threadgroup memory). One dispatch per frame or stripe after CDEF/CCSO. Must be bit-exact, which integer MSL can guarantee. |
| Deblock | 7.5% | **Good** | Edge-parallel within a direction (two passes: vertical edges then horizontal). |
| CDEF + CCSO | 4.6% | **Good** | 8×8-block parallel; direction search plus filter. |
| Loop restoration | 3.2% | **Good** | Per restoration unit; Wiener/self-guided filters are separable convolutions. |
| Inter prediction (MC, warp, optical flow, refinemv) | 30% | **Possible with restructuring** | Data-parallel per block, but avm interleaves parse and reconstruction, and intra blocks in inter frames depend on neighbors. Needs a two-phase decode (parse the whole frame, then batch inter prediction on the GPU, then intra and residual in dependency order), as hardware decoders do. AV2's decoder-side tools (optical-flow MV refinement, refinemv SAD search, warp) are compute-heavy and suit the GPU well. |
| MV projection / MV field | 6% | Partial | Frame-level, scatter-heavy. |
| Inverse transform + recon, intra prediction | ~4% | Poor alone | Small and dependency-bound. Only worth moving together with the inter path. |
| Entropy decode / parse | 19% | **No** | Strictly serial arithmetic decoding. Stays on the CPU and bounds speedup. |

Amdahl estimates for decode, assuming the GPU work overlaps the CPU (e.g. the GPU filters frame N while the CPU parses frame N+1):
- **In-loop filter chain on Metal** (GDF + deblock + CDEF/CCSO + LR), about 30% of x86 decode: ≈1.4x on x86-equivalent cores. On ARM today, where GDF is C, it is **≈2.5–3x**, since it removes the C GDF as well.
- **Plus batched inter prediction:** roughly 55–60% of decode moved, ≈2.2–2.5x on top of the filter chain.
- **Ceiling:** the CPU-bound parse plus MV work (~25%) caps playback at about 4x.

### Encoder (preset 5, single thread)

| Work | Share | Metal fit |
|---|---:|---|
| In-loop filter *search* (CDEF 3.8%, GDF 1.3%, deblock 1.2%, LR 0.9%) | ~7% | **Good**: frame-level exhaustive search over filter strengths and QP candidates. GDF search evaluates the inference for several QP indices per unit, which is embarrassingly parallel. |
| Motion estimation (HME/ME), TPL, temporal filtering (MCTF) | ~3% at preset 5 | **Good**: frame-level SAD search and propagation, the classic GPU offload in other encoders. Its share grows at faster presets, multi-threaded runs, and longer lookahead. |
| Mode decision: transforms 13%, prediction 22%, distortion 6% | ~41% | **Poor as-is**: each call works on a 4×4 to 64×64 block for well under a µs, inside per-candidate decision loops with early exits. A GPU round trip costs more than the work. |
| Mode decision: trellis/TCQ (11%), coefficient RD (13%), control logic (24%) | ~47% | **No**: sequential Viterbi over coefficients with entropy-context-dependent costs, plus recursive partition search. |
| Entropy coding | ~1% | No |

Amdahl estimates for encode:
- **Easy offload** (filter search plus frame-level ME/TPL/MCTF): ~10% of encode at preset 5, so **≤1.1x**. On ARM it is ~20% (GDF search is C there), so ≤1.25x.
- **Large encoder gains on GPU** would need a redesign: batch-evaluate prediction, transform and distortion for all candidates of a superblock on the GPU, keeping only decisions and TCQ on the CPU. That is a different encoder architecture, and its output would no longer match today's bit-for-bit.

### Recommended order for Apple Silicon

1. **NEON GDF** (inference, lap/cls, compensation, RDO error) in both libavm and SVT-AV2.
   - *Effort:* small.
   - *Expected gain:* largest; ~2x decode on Macs.
   - *Verification:* `cpu-xray` on macOS, where hardware counters are available.
2. **Metal in-loop filter chain** for playback.
   - *Gain:* removes another ~30% of decode CPU time and frees CPU for parse.
   - *Verification:* `metal-xray diff-test` for bit-exactness against the C filters, and `pick`/ABBA for timing.
3. **Metal frame-level encoder pre-analysis** (filter search, ME/TPL/MCTF).
   - *Gain:* ≤10–25% encode.
4. **Two-phase decode with batched GPU inter prediction.**
   - *Gain:* large, but a significant decoder restructure.

## Notes on cpu-xray from this campaign

- **Inlined frames ranked as functions.** `hunt` ranked inlined intrinsics (`_mm256_add_epi32`, `_mm256_srli_epi64` from `avx2intrin.h`) and the `string_fortified.h` `memcpy` wrapper as separate "functions" in Top Hotspots. Folding inline frames into the enclosing real symbol would have surfaced `av2_trellis_loop_diagonal_st8_avx2` (encode) and `gdf_inference_unit_avx2` (decode) directly.
- **Oracle overhead ranked first.** With `avmdec --md5` as the oracle, `MD5Transform` became the #1 decode target. The workload's own verification cost should be flagged or excluded.
- **compile_commands.json not found in the build directory.** AST chunk extraction failed until `compile_commands.json` was symlinked to the repo root. CMake writes it to the build directory (`Build/rel`, `build/`), which auto-detection could search.
- **CPU-time gate unreachable on this VM.** The A/A drift (±14–15%) made the gate unreachable for any change under ~15%. A deterministic −6.35% instruction delta and a consistent 1.06x point estimate could not be promoted. A separately named tier that accepts on Cachegrind instruction deltas plus in-run perf share shifts (both immune to steal and frequency noise) would help on cloud hosts.
- **Patch kept on revert.** `--revert-on-reject` kept the candidate patch in `iterations/iter_NNNN/candidate.patch`, which made it easy to re-apply and measure by other means.

## Reproduce

```bash
# profiles / stage tables
perf record -e task-clock -F 1999 --call-graph dwarf,16384 -o dec.data avmdec --rawvideo -o /dev/null niklas720_p5.ivf
perf script -i dec.data -F sym,ip --inline > dec.script
python3 stages.py dec.script dec      # or: enc

# kernel differential test (link against each project's gdf_block.c object for tables + C reference)
cc <project -I flags> -mavx2 -O2 -c gdf_block_avx2.c -o new.o
cc <project -I flags> -mavx2 -O2 -Dgdf_inference_unit_avx2=orig_gdf_inference_unit_avx2 \
   -Dgdf_set_lap_and_cls_unit_avx2=orig_lap -Dgdf_compensation_unit_avx2=orig_comp \
   -Dgdf_rdo_error_unit_avx2=orig_rdo -c original_gdf_block_avx2.c -o orig.o
cc gdf_diff_test.c new.o orig.o gdf_block.c.o -o gdf_diff_test && ./gdf_diff_test
```
