#include <stdint.h>
#if STRATEGY == 3
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#else
#error "packed_simd requires AVX2 or Arm DotProd"
#endif
#endif

// n values in whole 32-weight tiles. Scratch is n bytes for STRATEGY 2 only.
uint32_t kernel(const uint8_t *a, const uint8_t *b, unsigned n,
                unsigned param, uint8_t *scratch)
{
    const int8_t *x = (const int8_t *)b;
    uint32_t sum = 0;
#if STRATEGY == 3 && defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
#pragma clang loop vectorize(disable) unroll_count(UNROLL)
    for (unsigned k = 0; k < n; k += 32) {
        __m128i w = _mm_loadu_si128((const __m128i *)(a + k/2));
        __m256i both = _mm256_set_m128i(_mm_srli_epi16(w, 4), w);
        __m256i weights = _mm256_sub_epi8(_mm256_and_si256(both, _mm256_set1_epi8(15)),
                                         _mm256_set1_epi8(8));
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + k));
        // abs(-128) gives unsigned 128. Apply the sign to the narrow weights.
        // Two products fit in int16, so maddubs cannot saturate.
        __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(weights, v));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
    typedef uint32_t u32x8 __attribute__((vector_size(32)));
    sum = __builtin_reduce_add((u32x8)acc);
#elif STRATEGY == 3
    int32x4_t acc = vdupq_n_s32(0);
#pragma clang loop vectorize(disable) unroll_count(UNROLL)
    for (unsigned k = 0; k < n; k += 32) {
        uint8x16_t w = vld1q_u8(a + k/2);
        int8x16_t lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(w, vdupq_n_u8(15)), vdupq_n_u8(8)));
        int8x16_t hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(w, 4), vdupq_n_u8(8)));
        acc = vdotq_s32(acc, lo, vld1q_s8(x + k));
        acc = vdotq_s32(acc, hi, vld1q_s8(x + k + 16));
    }
    sum = vaddvq_u32(vreinterpretq_u32_s32(acc));
#elif STRATEGY == 2
    int8_t *w = (int8_t *)scratch;
    for (unsigned k = 0; k < n; k += 32) {
        for (unsigned i = 0; i < 16; ++i) {
            int p = a[k/2 + i];
            w[k+i] = (p & 15) - 8;
            w[k+i+16] = (p >> 4) - 8;
        }
    }
#pragma clang loop vectorize(enable) interleave_count(UNROLL)
    for (unsigned i = 0; i < n; ++i)
        sum += w[i] * x[i];
#else
#pragma clang loop vectorize(disable) unroll_count(UNROLL)
    for (unsigned k = 0; k < n; k += 32) {
        for (unsigned i = 0; i < 16; ++i) {
            int p = a[k/2+i], lo = x[k+i], hi = x[k+i+16];
#if STRATEGY == 0
            sum += (p & 15) * lo + (p >> 4) * hi - 8 * (lo + hi);
#else
            sum += ((p & 15) - 8) * lo + ((p >> 4) - 8) * hi;
#endif
        }
    }
#endif
    return sum;
}
