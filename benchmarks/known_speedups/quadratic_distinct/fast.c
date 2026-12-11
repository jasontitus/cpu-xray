/* Fixed: sort a copy, then count value changes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_unsigned(const void *a, const void *b) {
    unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    return (x > y) - (x < y);
}

__attribute__((noinline)) static size_t count_distinct(const unsigned *v, size_t n) {
    if (n == 0) return 0;
    unsigned *copy = malloc(n * sizeof *copy);
    memcpy(copy, v, n * sizeof *copy);
    qsort(copy, n, sizeof *copy, cmp_unsigned);
    size_t distinct = 1;
    for (size_t i = 1; i < n; i++) distinct += copy[i] != copy[i - 1];
    free(copy);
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
