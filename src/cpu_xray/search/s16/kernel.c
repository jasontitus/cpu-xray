#include <stdint.h>

// Return low 16 bits of the rounded dot, matching reference.c for shift 0..15.
// Only bits 0..30 of the sum can reach the output. Wrapping is intentional.
uint32_t kernel(const uint8_t *a, const uint8_t *b, unsigned n,
                unsigned shift, uint8_t *scratch)
{
    uint32_t sum = 32767u >> shift;
    unsigned i = 0;
#if STRATEGY == 2
    typedef int16_t half8 __attribute__((vector_size(16)));
    typedef int32_t full8 __attribute__((vector_size(32)));
    typedef uint32_t sum8 __attribute__((vector_size(32)));
    sum8 acc = {0};
#pragma clang loop unroll_count(UNROLL)
    for (; n-i >= 8; i += 8) {
        half8 x, y;
        __builtin_memcpy(&x, a + 2*i, 16);
        __builtin_memcpy(&y, b + 2*i, 16);
        acc += (sum8)(__builtin_convertvector(x, full8) * __builtin_convertvector(y, full8));
    }
    sum += __builtin_reduce_add(acc);
#endif
#if STRATEGY == 1
#pragma clang loop vectorize(enable) interleave_count(UNROLL)
#else
#pragma clang loop vectorize(disable) interleave(disable) unroll_count(UNROLL)
#endif
    for (; i < n; ++i) {
        int16_t x, y;
        __builtin_memcpy(&x, a + 2*i, 2);
        __builtin_memcpy(&y, b + 2*i, 2);
        sum += (uint32_t)((int32_t)x * y);
    }
    return (uint16_t)(sum >> (15 - shift));
}
