#include <stdint.h>

// n is a multiple of 32. Packed low/high halves, offset by 8.
// Return the signed dot as its uint32_t bit pattern.
uint32_t reference(const uint8_t *a, const uint8_t *b, unsigned n,
                   unsigned param, uint8_t *scratch)
{
    const int8_t *x = (const int8_t *)b;
    uint32_t sum = 0;
    // Keep Clang from turning the outer loop into hundreds of gathers.
#pragma clang loop vectorize(disable) unroll(disable)
    for (unsigned k = 0; k < n; k += 32) {
#pragma clang loop vectorize(enable) vectorize_width(16)
        for (unsigned i = 0; i < 16; ++i) {
            int pair = a[k/2 + i];
            sum += ((pair & 15) - 8) * x[k+i] + ((pair >> 4) - 8) * x[k+i+16];
        }
    }
    return sum;
}
