# ESP32 native kernels with CPU X-Ray

This ESP-IDF example tests two small C APIs. Copy [components/xray_kernels](../../src/cpu_xray/esp32/firmware/components/xray_kernels)
into an IDF project's `components` directory, require `xray_kernels` and include
`xray_kernels.h`. The component has no esp-dsp or esp-nn dependency. Adoption
requires an explicit call from the application or library.

## What changed

| 1,024 elements, internal buffers | Reference guest instructions | Candidate guest instructions | Reduction |
|---|---:|---:|---:|
| ESP32-S3 packed INT4 × INT8, scalar C vs PIE | 9,001 | 285 | 96.8% |
| ESP32-C3 signed 16-bit dot product, esp-dsp ANSI vs C | 12,310 | 4,882 | 60.3% |
| ESP32-C3 packed INT4 × INT8, scalar C vs unrolled C | 7,398 | 6,634 | 10.3% |

These are **QEMU instruction counts**. The data do not establish board cycles,
PSRAM bandwidth or application speedups. [results.json](results.json) includes
32, 256 and 1,024 elements, firmware checks and symbol sizes. The S3 packed
count includes 14 instructions in the alignment dispatcher and 271 in the
assembly routine. On the C3, the smaller two-pair loop uses 122 bytes of code.
A four-way GCC unroll experiment took 6,480 instructions but occupied 392 bytes.

**Loop width depends on both workload and flash budget.** The sweep builds
five DSP variants together. On C3, the eight-wide variant uses 4,512 guest
instructions for 1,024 elements, down 63.3% from the ANSI path. It costs
246 bytes of code. The four-wide default costs 146 bytes and uses 170
instructions for short, 32-element inputs, compared to 172 for eight-wide.
The two-wide variant takes 110 bytes and uses 5,650 instructions at length
1,024. The 16-wide variant reduces the 1,024-element count to 4,330
(64.8% below ANSI) for 386 bytes of code. At 32 elements it takes 176 instructions.
The symbol sizes exclude alignment, literal pools and caller code.

The S3 implementation loads the next weight block while accumulating
the current one. Its final iteration omits the load. Relative to the previous
loop, the 1,024-element count fell from 315 to 285 and code grew from
227 to 255 bytes including dispatch. At 32 elements the count rose from
36 to 37.

**The important INT4 comparison is against INT8 PIE.** Our aligned S3 INT8
reference needs only 165 guest instructions for the same 1,024 products once
the weights are expanded. INT4 uses 512 instead of 1,024 weight bytes.
Activations still use 1,024 bytes. The packed kernel saves space and avoids
a scratch pass. Whether that wins on throughput depends on the memory path.
The optional PSRAM run compares the two representations directly.

### Kernel contracts

* `xray_dot_q4_s8(weights, activations, blocks)` returns an exact signed
  32-bit dot product. Each block packs 32 weights in 16 bytes. The low
  nibble of byte i encodes weight i plus 8, the high nibble encodes weight
  i+16 plus 8. Use up to 65,535 blocks per call so even the largest positive
  sum fits. For a partial block, zero-pad activations and encode zero weights
  as nibble 8. Align both arrays to 16 bytes for S3 PIE. Byte-offset inputs
  fall back to C. The assembly reads exactly one packed block and two activation
  vectors per iteration. It masks the shifted bytes before subtracting 8,
  then accumulates two signed vector products in ACCX. Use normal task context
  with IDF's PIE state management.
* This primitive handles the integer part of a matrix row. The split-nibble
  layout resembles the data bytes of Q4_0. Strip scale fields first and apply
  differing per-block scales to individual block results before reduction.
  No GGML metadata, quantization correction, bias or requantization is included.
* `xray_dot_s16(a, b, &out, len, shift)` implements the wrapping result of
  [dsps_dotprod_s16_ansi](https://github.com/espressif/esp-dsp/blob/84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4/modules/dotprod/fixed/dsps_dotprod_s16_ansi.c)
  for nonnegative lengths and shifts 0 through 15. It returns -1 outside
  that domain. The inputs require natural 16-bit alignment. The rounding
  constant is `32767 >> shift`. Only bits 15−shift through 30−shift of
  the sum reach the result, so unsigned 32-bit accumulation preserves all
  needed bits even when it wraps. This argument depends on the final narrow
  result and does not apply to a saturated or full-width output.
  [esp-dsp dispatch](https://github.com/espressif/esp-dsp/blob/84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4/modules/dotprod/include/dsps_dotprod.h)
  uses the ANSI path on C3/C5/C6 at this revision. S3 already has an
  optimized fixed-point path, so its ANSI comparison is only a control.

## Reproduce the measurements

The ESP32 command operates on the bundled dot-product benchmark. It creates
an editable project on first use and reuses that project on later runs. Change
the candidates in `components/xray_kernels` and rerun the same command.
An unrelated IDF app needs its own reference, test data and measurement markers.

From the repository root, use an exported ESP-IDF **v6.0** environment with
both Espressif GCC toolchains, Espressif QEMU for Xtensa and RISC-V, and host
Clang with ASan and UBSan. The report and host check work without IDF.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m cpu_xray esp32 report benchmarks/esp32/results.json
python3 -m cpu_xray esp32 check xray-esp32 --sweep
python3 -m cpu_xray esp32 run xray-esp32 --sweep
```

To reproduce the full receipt with the actual upstream ANSI reference,
additional C5/C6 builds and the S3 quad PSRAM variant, run the following.

```sh
git clone https://github.com/espressif/esp-dsp.git xray-esp32/build/esp-dsp
git -C xray-esp32/build/esp-dsp checkout --detach 84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4
DSP="$PWD/xray-esp32/build/esp-dsp"
python3 -m cpu_xray discover --source-dir "$DSP/modules/dotprod/fixed" \
    --entry dsps_dotprod_s16_ansi --json
python3 -m cpu_xray esp32 run xray-esp32 --sweep --psram --esp-dsp "$DSP" \
    --target esp32c3 --target esp32s3 --target esp32c5 --target esp32c6
```

To shortlist DSP loops that fit a code budget, add `--max-dsp-bytes 150`
to `esp32 report`. It selects the fewest guest instructions for each tested
length among eligible symbols, using the smaller symbol to break ties. The
limit includes the function body only. With the saved C3 sweep this selects
the four-wide loop at all three lengths. Add `--json` for machine-readable
results. Recheck the chosen loop on hardware before deploying it.

The default output is `xray-esp32/build/results.json`. Use `--out-json`
to keep separate runs. Omitting `--esp-dsp` uses the self-contained
64-bit reference. Omitting `--sweep` builds only the public DSP variant,
which defaults to four-wide. To test a selected width and placement, run

```sh
python3 -m cpu_xray esp32 run xray-esp32 --iram --dsp-width 16 --esp-dsp "$DSP"
```

This saves [the IRAM receipt](iram-results.json) in `build/iram-results.json` and verifies the candidate symbols
landed in the linked IRAM sections. `--psram` changes the matrix data placement
independently. For the standalone component, use IDF CMake options
`-DXRAY_DSP_WIDTH=16` and `-DXRAY_IRAM=ON`. Check RAM use in the link map.
Relocation alone provides no interrupt-safety guarantee. Use physical boards
to compare cycles with flash-resident code.
For a minimal app project without checks on the host, use
`python3 -m cpu_xray esp32 init my-bench` and the usual IDF tools.
The project can be built without network access once toolchains are installed.

### What the checks cover

1. CPU X-Ray's `run_differential_micro_fuzz` compares host C implementations
   on edge cases, offset buffers, canaries and seeded lengths under Clang.
   The independent host decoder extracts one weight at a time. The host
   excludes PIE and skips host performance comparisons.
2. The real IDF firmware boots in the C3 and S3 QEMU machines. It checks
   all byte encodings, sign extremes, zero length, unaligned fallback, multiple
   blocks, fixed-point tails, overflow, invalid parameters and all 16 supported
   shifts. The PSRAM variant also compares all 128 matrix rows against scalar C.
3. Two further boots record one guest instruction per translation block.
   The runner filters kernel ELF ranges and requires a single entry per
   symbol between markers. Consecutive identical PCs are collapsed because
   QEMU logs dispatch retries, including interrupt and register-window handling.
   The measured loops have no single-instruction self-loops. Check that
   assumption and include any new helper symbols before extending the runner.
   Counts exclude unrelated code, traps, clock ticks and cache stalls.
   The full sweep ran with Espressif QEMU builds
   `esp_develop_9.2.2_20250817` and `esp_develop_9.2.2_20260417`.
   The kernel hashes, checks and instruction counts agreed on both builds.
4. The C5 and C6 builds are compile-only. All eight compared kernel bodies in the sweep
   matched the C3 byte for byte. This does not imply identical clock rates,
   cache behavior or instruction timing.

## Board timing

Flash the appropriate IDF build to a test board using the normal IDF workflow.
Match the PSRAM mode to the board. A full UART run prints `XRAY_PASS`, nine
ABBA rounds per comparison and `XRAY_DONE`. Keep clock settings stable, record
board and memory configuration, and save one clean run per file. Analyze it
with `cpu-xray esp32 board xray-esp32/build/results.json board-uart.log`.
The reader checks the target and ELF digest against the saved build.
QEMU emits the same serial format, so use physical captures only for this
step. A digest establishes the build identity and cannot certify the device.

Each in-memory batch measures 16 calls on 1,024 elements. The S3 PSRAM
comparison measures one 128 × 1,024 matrix-vector operation per batch, with
64 KiB packed or 128 KiB expanded weights and internal activations. Setup
and expansion are outside timing. Each paired comparison has a corresponding
A/A control. CPU X-Ray computes Student-t intervals on per-round log ratios
with a Bonferroni correction across the comparisons and controls in one log.
A ratio above 1 favors the second kernel in the label. The analyzer withholds
a gain when the control excludes 1, varies by more than 25%, or the gain's
lower bound fails to clear the measured control spread.
These short-run intervals include interrupt noise and do not establish an
end-to-end inference gain.

## Where to look next

[IDF v6.0 Kconfig](https://github.com/espressif/esp-idf/blob/v6.0/components/esp_libc/Kconfig)
defaults to Picolibc with GCC. The S3 ELF still resolves memcpy, memmove,
memset, memchr and strlen to [ROM addresses](https://github.com/espressif/esp-idf/blob/v6.0/components/esp_rom/esp32s3/ld/esp32s3.rom.libc.ld).
Check the final link and benchmark explicit replacements before changing libc.
Batch math needs independent numerical error tests. Storage and networking
need board traces of flash stalls, buffer ownership, DMA and radio behavior.
These experiments make no claims about those workloads.
