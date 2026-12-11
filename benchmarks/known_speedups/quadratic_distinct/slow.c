/* Known fix: count_distinct() compares every pair; sorting a copy is O(n log n). */
#include <stdio.h>
#include <stdlib.h>

__attribute__((noinline)) static size_t count_distinct(const unsigned *v, size_t n) {
    size_t distinct = 0;
    for (size_t i = 0; i < n; i++) {
        size_t j = 0;
        while (j < i && v[j] != v[i]) j++;
        if (j == i) distinct++;
    }
    return distinct;
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? strtoul(argv[1], NULL, 10) : 20000;
    unsigned *v = malloc(n * sizeof *v);
    if (!v) return 1;
    unsigned x = 12345;
    for (size_t i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        v[i] = (x >> 8) % (unsigned)(4 * n + 1);
    }
    printf("%zu\n", count_distinct(v, n));
    free(v);
    return 0;
}
