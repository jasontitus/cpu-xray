/* Known fix, small on purpose (~8%): a validation pass recomputes a hash that
   the main loop already produced. Measures the gate's power near the threshold. */
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline)) static unsigned long fnv_hash(const unsigned char *b, size_t n) {
    unsigned long h = 1469598103934665603ul;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ul;
    return h;
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? strtoul(argv[1], NULL, 10) : 1 << 20;
    int passes = argc > 2 ? atoi(argv[2]) : 12;
    unsigned char *b = malloc(n);
    if (!b) return 1;
    unsigned long total = 0, last = 0;
    for (int p = 0; p < passes; p++) {
        for (size_t i = 0; i < n; i += 4096) b[i] = (unsigned char)(b[i] + p);
        last = fnv_hash(b, n);
        total = total * 31 + last;
        __asm__ __volatile__("" : : "r"(b) : "memory");
    }
    if (fnv_hash(b, n) != last) return 2; /* redundant: b has not changed since the last pass */
    printf("%lu\n", total);
    free(b);
    return 0;
}
