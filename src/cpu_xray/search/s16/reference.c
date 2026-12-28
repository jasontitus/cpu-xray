#include <stdint.h>

// Unsaturated ANSI-style Q15 dot. n signed samples, shift in [0,15].
uint32_t reference(const uint8_t *a, const uint8_t *b, unsigned n,
                   unsigned shift, uint8_t *scratch)
{
    int64_t sum = 32767 >> shift;
    for (unsigned i = 0; i < n; ++i) {
        int16_t x, y;
        __builtin_memcpy(&x, a + 2*i, 2);
        __builtin_memcpy(&y, b + 2*i, 2);
        sum += (int32_t)x * y;
    }
    return (uint16_t)(sum >> (15 - shift));
}
