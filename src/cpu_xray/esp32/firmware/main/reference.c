#include <stdint.h>

// Fused scalar baseline, one read per pair, no intermediate weight array.
int32_t ref_q4(const uint8_t *w, const int8_t *x, unsigned blocks)
{
    int32_t acc = 0;
    for (unsigned k = 0; k < blocks; ++k, w += 16, x += 32) {
        for (int i = 0; i < 16; ++i) {
            int pair = w[i];
            acc += ((pair & 15) - 8) * x[i] + ((pair >> 4) - 8) * x[i + 16];
        }
    }
    return acc;
}

#ifndef XRAY_UPSTREAM_DSP
// Reproduce esp-dsp's ANSI Q15 shift/rounding for the supported domain.
int ref_s16(const int16_t *a, const int16_t *b, int16_t *out,
            int len, int8_t shift)
{
    int64_t sum = 32767 >> shift;
    for (int i = 0; i < len; ++i)
        sum += (int32_t)a[i] * b[i];
    *out = (int16_t)(sum >> (15 - shift));
    return 0;
}
#endif
