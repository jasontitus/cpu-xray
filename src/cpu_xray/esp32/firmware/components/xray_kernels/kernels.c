#include "xray_kernels.h"

#ifdef XRAY_IRAM
#include "esp_attr.h"
#define XRAY_CODE IRAM_ATTR
#else
#define XRAY_CODE
#endif

#ifndef XRAY_DSP_WIDTH
#define XRAY_DSP_WIDTH 4
#endif
#if XRAY_DSP_WIDTH != 1 && XRAY_DSP_WIDTH != 2 && XRAY_DSP_WIDTH != 4 && XRAY_DSP_WIDTH != 8 && XRAY_DSP_WIDTH != 16
#error "Unsupported XRAY_DSP_WIDTH"
#endif

#ifdef XRAY_S3_PIE
extern int32_t xray_q4_aligned(const uint8_t *, const int8_t *, unsigned);
#endif

static inline int32_t dot_pair(int pair, const int8_t *x)
{
    return ((pair & 15) - 8) * x[0] + ((pair >> 4) - 8) * x[16];
}

int32_t XRAY_CODE xray_dot_q4_s8(const uint8_t *w, const int8_t *x, unsigned blocks)
{
#ifdef XRAY_S3_PIE
    if (blocks && (((uintptr_t)w | (uintptr_t)x) & 15u) == 0)
        return xray_q4_aligned(w, x, blocks);
#endif
    int32_t acc = 0;
    for (unsigned k = 0; k < blocks; ++k, w += 16, x += 32) {
        for (int i = 0; i < 16; i += 2) {
            acc += dot_pair(w[i], x + i);
            acc += dot_pair(w[i + 1], x + i + 1);
        }
    }
    return acc;
}

static inline __attribute__((always_inline))
int dot_s16(const int16_t *a, const int16_t *b, int16_t *out,
                 int len, int8_t shift, int width)
{
    if (len < 0 || (unsigned)shift > 15)
        return -1;

    // Only bits [15-shift, 30-shift] survive. Modular addition preserves
    // those bits even for a negative sum or repeated 32-bit wraparound.
    uint32_t sum = 0x7fffu >> shift;
    // Peel the remainder up front so the bulk loop needs no tail state.
    while (len & (width - 1)) {
        sum += (uint32_t)((int32_t)*a * *b);
        ++a;
        ++b;
        --len;
    }
    for (; len; len -= width, a += width, b += width) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
        for (int i = 0; i < width; ++i)
            sum += (uint32_t)((int32_t)a[i] * b[i]);
    }
    *out = (int16_t)(sum >> (15 - shift));
    return 0;
}

#define DEFINE_S16(name, width) \
    int XRAY_CODE name(const int16_t *a, const int16_t *b, int16_t *out, int len, int8_t shift) \
    { return dot_s16(a, b, out, len, shift, width); }

DEFINE_S16(xray_dot_s16, XRAY_DSP_WIDTH)
#ifdef XRAY_SWEEP
DEFINE_S16(xray_s16_u1, 1)
DEFINE_S16(xray_s16_u2, 2)
DEFINE_S16(xray_s16_u8, 8)
DEFINE_S16(xray_s16_u16, 16)
#endif
