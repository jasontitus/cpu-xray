# Offline tuning example

The candidate uses two lanes by default. The tuning block also tests eight.
Both variants must preserve the scalar sum on every input, including tails.

```c
#include <stdint.h>
#include <stddef.h>
#define WIDTH 2
uint64_t sum_bytes(const uint8_t *p, size_t n) {
    uint64_t sum = 0;
    size_t i = 0;
    for (; n - i >= WIDTH; i += WIDTH)
        for (size_t j = 0; j < WIDTH; ++j) sum += p[i + j];
    for (; i < n; ++i) sum += p[i];
    return sum;
}
```
```tuning
[{"label":"wide","defines":{"WIDTH":8}}]
```
