/* Fixed: the length is computed once. */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((noinline)) static void upcase(char *s) {
    size_t n = strlen(s);
    for (size_t i = 0; i < n; i++) s[i] = (char)toupper((unsigned char)s[i]);
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? strtoul(argv[1], NULL, 10) : 20000;
    int reps = argc > 2 ? atoi(argv[2]) : 20;
    char *buf = malloc(n + 1);
    if (!buf) return 1;
    unsigned long checksum = 0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i < n; i++) buf[i] = (char)('a' + (i * 7 + r) % 26);
        buf[n] = 0;
        upcase(buf);
        for (size_t i = 0; i < n; i += 97) checksum = checksum * 31 + (unsigned char)buf[i];
    }
    printf("%lu\n", checksum);
    free(buf);
    return 0;
}
