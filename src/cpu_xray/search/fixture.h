// Generated plan.h defines shape, alignment, parameters and the two sets of sizes.
#include <stdint.h>
#include "plan.h"

typedef uint32_t function(const uint8_t *, const uint8_t *, unsigned, unsigned, uint8_t *);
extern function reference, kernel;

static const unsigned train[] = {TRAIN}, holdout[] = {HOLDOUT}, parameters[] = {PARAMETERS};
#define COUNT(v) ((unsigned)(sizeof(v)/sizeof((v)[0])))

static void fill(uint8_t *p, unsigned bytes, uint32_t seed)
{
    for (unsigned i = 0; i < bytes; ++i) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = seed >> 24;
    }
}

static unsigned argument(unsigned i, int held)
{
    return parameters[(i * 7 + (held ? 3 : 0)) % COUNT(parameters)];
}
