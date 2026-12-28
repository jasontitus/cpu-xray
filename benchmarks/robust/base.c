#include <stdint.h>
#include <stddef.h>
uint64_t sum_bytes(const uint8_t *p, size_t n) {
    uint64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += p[i];
    return sum;
}
