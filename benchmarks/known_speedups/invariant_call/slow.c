/* Known fix: checksum() of an unchanged buffer is recomputed on every repetition.
   The empty asm stands in for code the compiler cannot see through. */
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline)) static unsigned long checksum(const unsigned char *b, size_t n) {
    unsigned long h = 1469598103934665603ul;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ul;
    return h;
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? strtoul(argv[1], NULL, 10) : 1 << 20;
    int reps = argc > 2 ? atoi(argv[2]) : 60;
    unsigned char *b = malloc(n);
    if (!b) return 1;
    for (size_t i = 0; i < n; i++) b[i] = (unsigned char)(i * 131 + 7);
    unsigned long total = 0;
    for (int r = 0; r < reps; r++) {
        total += checksum(b, n) ^ (unsigned long)r;
        __asm__ __volatile__("" : : "r"(b) : "memory"); /* the compiler must assume b may change */
    }
    printf("%lu\n", total);
    free(b);
    return 0;
}
