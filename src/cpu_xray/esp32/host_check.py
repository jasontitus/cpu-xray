"""Exercise the portable paths with cpu-xray's guarded C byte-transform harness."""
from pathlib import Path
import tempfile

from cpu_xray.diff_tester import run_differential_micro_fuzz

TEMPLATE = Path(__file__).resolve().parent / "firmware"

# Each record returns every Q15 shift, plus packed dot products for whole tiles.
# The reference decodes weights one lane at a time, independent of the pair loop.
DRIVER = r"""
static size_t check(const uint8_t *p, size_t n, uint8_t *out)
{
    size_t used = 0;
    int16_t a[128], b[128];
    size_t count = n / 4;
    if (count > 128) count = 128;
    memcpy(a, p, 2 * count);
    memcpy(b, p + 2 * count, 2 * count);
    for (int shift = 0; shift < 16; ++shift) {
        int16_t result;
        DOT16(a, b, &result, count, shift);
#ifdef XRAY_SWEEP
        int16_t other;
#ifdef XRAY_HAS_U16
        if (xray_s16_u16(a,b,&other,count,shift) || other != result)
            abort();
#endif
        if (xray_s16_u1(a,b,&other,count,shift) || other != result ||
            xray_s16_u2(a,b,&other,count,shift) || other != result ||
            xray_s16_u8(a,b,&other,count,shift) || other != result)
            abort();
#endif
        memcpy(out + used, &result, 2);
        used += 2;
    }
    unsigned blocks = n / 48;
    const int8_t *x = (const int8_t *)(p + 16 * blocks);
#ifdef REFERENCE
    int32_t dot = 0;
    for (unsigned i = 0; i < 32 * blocks; ++i) {
        uint8_t byte = p[16 * (i / 32) + (i % 16)];
        int weight = ((byte >> ((i & 16) ? 4 : 0)) & 15) - 8;
        dot += weight * x[i];
    }
#else
    int32_t dot = xray_dot_q4_s8(p, x, blocks);
#endif
    memcpy(out + used, &dot, 4);
    return used + 4;
}
"""


def verify(project=TEMPLATE, sweep=False, width=4):
    project = project.resolve()
    with tempfile.TemporaryDirectory() as directory:
        baseline = Path(directory) / "ref.c"
        candidate = Path(directory) / "opt.c"
        baseline.write_text(f'#include "{project}/main/reference.c"\n'
                            '#define REFERENCE 1\n#define DOT16 ref_s16\n' + DRIVER)
        define = "#define XRAY_SWEEP 1\n" if sweep else ""
        define += f"#define XRAY_DSP_WIDTH {width}\n"
        candidate.write_text(define + f'#include "{project}/components/xray_kernels/kernels.c"\n'
                             '#define DOT16 xray_dot_s16\n' + DRIVER)
        return run_differential_micro_fuzz(
            baseline, candidate, function_name="check", abi="byte_transform",
            check_unaligned=True, run_abba_on_pass=False,
        )
