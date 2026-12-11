/* Fixed: row-major traversal (unsigned wraparound makes the sum order-independent). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N 4096

__attribute__((noinline)) static uint32_t sum_matrix(const uint32_t *m) {
    uint32_t sum = 0;
    for (size_t i = 0; i < N; i++)
        for (size_t j = 0; j < N; j++) sum += m[i * N + j] * (uint32_t)(j + 1);
    return sum;
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 12;
    uint32_t *m = malloc((size_t)N * N * sizeof *m);
    if (!m) return 1;
    for (size_t k = 0; k < (size_t)N * N; k++) m[k] = (uint32_t)k ^ (uint32_t)(k >> 7);
    uint32_t total = 0;
    for (int r = 0; r < reps; r++) {
        total = total * 31u + sum_matrix(m);
        __asm__ __volatile__("" : : "r"(m) : "memory"); /* keep every call */
    }
    printf("%u\n", total);
    free(m);
    return 0;
}
